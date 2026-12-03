import os.path
import math
import argparse
import random
import numpy as np
import logging
import shutil
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch
from tqdm import tqdm

from utils1 import utils_logger
from utils1 import utils_image as util
from utils1 import utils_option as option
from utils1.utils_dist import get_dist_info, init_dist

from data.select_dataset import define_Dataset

import warnings
warnings.filterwarnings("ignore")

def define_Model(opt):
    model = opt['model']      # one input: L

    if model == 'plain':
        from model_plain import ModelPlain as M
    else:
        raise NotImplementedError('Model [{:s}] is not defined.'.format(model))

    m = M(opt)

    print('Training model [{:s}] is created.'.format(m.__class__.__name__))
    return m

def main(json_path='configs/m3fd_pretrain.json'):
    '''
    # ----------------------------------------
    # Step--1 (prepare opt)
    # ----------------------------------------
    '''
    global train_size
    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default=json_path, help='Path to option JSON file.')
    parser.add_argument('--launcher', default='pytorch', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--dist', default=False)
    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)
    opt['dist'] = args.dist
    if opt['datasets']['train']['crop_size'] != 128 or opt['datasets']['train']['resize_size'] != 128:
        raise ValueError('The fixed 32x32 Mamba scan requires 128x128 training tiles')
    if opt['train'].get('head_epochs', 0) and opt['train']['epoch'] != opt['train']['head_epochs'] + opt['train']['joint_epochs']:
        raise ValueError('Total epochs must equal head_epochs + joint_epochs')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for Mamba training; check the GPU allocation in PyCharm')
    if opt['dist']:
        init_dist('pytorch')

    opt['rank'], opt['world_size'] = get_dist_info()
    if opt['rank'] == 0:
        for key, path in opt['path'].items():
            print(path)
        util.mkdirs((path for key, path in opt['path'].items() if 'pretrained' not in key))

    state_path = os.path.join(opt['path']['models'], 'training_state.pth')
    resume_state = torch.load(state_path, map_location='cpu') if os.path.isfile(state_path) else None
    start_epoch = 0
    current_step = 0
    if resume_state is not None:
        head_epochs = opt['train'].get('head_epochs', 0)
        if head_epochs:
            expected_stage = 'head' if resume_state['epoch'] < head_epochs else 'joint'
            if resume_state['stage'] != expected_stage:
                raise RuntimeError('Saved training stage does not match head_epochs')
        start_epoch = resume_state['epoch'] + 1
        current_step = resume_state['current_step']
        checkpoint = os.path.join(opt['path']['models'],
                                  '{}_WMamba.pth'.format(resume_state['epoch']))
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError('Resume checkpoint missing: {}'.format(checkpoint))
        opt['path']['pretrained_netG'] = checkpoint
        print('Resuming from epoch {} (step {})'.format(resume_state['epoch'], current_step))

    if opt['rank'] == 0:
        option.save(opt)

    opt = option.dict_to_nonedict(opt)

    if opt['rank'] == 0:
        logger_name = 'train'
        utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
        logger = logging.getLogger(logger_name)
        logger.info(option.dict2str(opt))
    # ----------------------------------------
    # seed
    # ----------------------------------------
    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    print('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    '''
    # ----------------------------------------
    # Step--2 (creat dataloader)
    # ----------------------------------------
    '''
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            #定义数据集 在这里就已经将彩色的VI变成单通道灰度图了
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            if opt['rank'] == 0:
                logger.info('Number of train images: {:,d}, iters: {:,d}'.format(len(train_set), train_size))
            if opt['dist']:
                train_sampler = DistributedSampler(train_set, shuffle=dataset_opt['dataloader_shuffle'], drop_last=True, seed=seed)
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size']//opt['num_gpu'],
                                          shuffle=False,
                                          num_workers=dataset_opt['dataloader_num_workers']//opt['num_gpu'],
                                          drop_last=True,
                                          pin_memory=True,
                                          sampler=train_sampler)
            else:
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size'],
                                          shuffle=dataset_opt['dataloader_shuffle'],
                                          num_workers=dataset_opt['dataloader_num_workers'],
                                          drop_last=True,
                                          pin_memory=True)

        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)

    '''
    # ----------------------------------------
    # Step--3 (initialize model)
    # ----------------------------------------
    '''
    model = define_Model(opt)
    model.init_train(resume_state)

    '''
    # ----------------------------------------
    # Step--4 (main training)
    # ----------------------------------------
    '''

    last_three_epochs = []
    min_loss = resume_state.get('min_loss', float('inf')) if resume_state else float('inf')
    best_epoch = resume_state.get('best_epoch') if resume_state else None
    for epoch in range(start_epoch, opt['train']['epoch']):
        if opt['dist']:
            train_sampler.set_epoch(epoch)
        head_epochs = opt['train'].get('head_epochs', 0)
        if head_epochs and epoch == head_epochs:
            model.save_network(opt['path']['models'], model.netG, 'WMamba', 'head')
            model.start_joint_stage()
            min_loss = float('inf')
            best_epoch = None
        elif not head_epochs and epoch == opt['train']['sal_epochs']:
            if opt['train']['sal_epochs'] > 0:
                sal_best = os.path.join(opt['path']['models'], 'best_WMamba.pth')
                model.get_bare_model(model.netG).load_state_dict(torch.load(sal_best, map_location='cpu'))
            model.save_network(opt['path']['models'], model.netG, 'WMamba', 'sal')
            model.start_glare_stage()
            min_loss = float('inf')
            best_epoch = None
        epoch_loss_sum = 0.0
        epoch_steps = 0
        for i, train_data in tqdm(enumerate(train_loader),total=len(train_loader)):
            print('current_step:{}'.format(current_step))
            current_step += 1
            model.feed_data(train_data, need_GT=False)
            model.optimize_parameters(current_step)
            epoch_loss_sum += model.current_log()['Fusion_loss']
            epoch_steps += 1

        model.update_learning_rate(epoch)

        if opt['rank'] == 0:
            # 获取日志信息
            logs = model.current_log()  # such as loss

            message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> '.format(epoch, current_step,
                                                                      model.current_learning_rate())
            # 添加所有键值对
            for k, v in logs.items():  # merge log information into message
                message += '{:s}: {:.3e} '.format(k, v)
            message += 'epoch_mean_loss: {:.3e}'.format(epoch_loss_sum / epoch_steps)
            logger.info(message)


        if opt['rank'] == 0:
            logs = model.current_log()
            current_loss = epoch_loss_sum / epoch_steps

            external_selection = opt['train'].get('selection_mode') == 'pareto_external'
            if not external_selection and len(last_three_epochs) >= 5:
                oldest_epoch = last_three_epochs.pop(0)
                oldest_model_path = '{}/{}_WMamba.pth'.format(opt['path']['models'], oldest_epoch)
                os.remove(oldest_model_path)

            last_three_epochs.append(epoch)

            save_dir = opt['path']['models']
            model_save_path = '{}/{}_WMamba.pth'.format(save_dir, epoch)
            model.save_network(save_dir, model.netG, 'WMamba', epoch)
            logger.info('Saving the model for epoch {}. Save path is: {}'.format(epoch, model_save_path))

            if external_selection:
                model.save_network(save_dir, model.netG, 'WMamba', 'latest')
                logger.info('Saved epoch {} as latest Pareto candidate; best.pt uses training loss until external evaluation.'.format(epoch))
            if (not head_epochs or epoch >= head_epochs) and current_loss < min_loss:
                min_loss = current_loss
                best_epoch = epoch
                shutil.copyfile(model_save_path, os.path.join(save_dir, 'best_WMamba.pth.tmp'))
                os.replace(os.path.join(save_dir, 'best_WMamba.pth.tmp'),
                           os.path.join(save_dir, 'best_WMamba.pth'))
                shutil.copyfile(model_save_path, os.path.join(save_dir, 'best.pt.tmp'))
                os.replace(os.path.join(save_dir, 'best.pt.tmp'), os.path.join(save_dir, 'best.pt'))
                logs = model.current_log()  # such as loss
                message_best = '<Training-loss best for epoch {}. Save path is: {}> '.format(best_epoch, save_dir)
                for k, v in logs.items():  # merge log information into message
                    message_best += '{:s}: {:.3e} '.format(k, v)
                logger.info(message_best)
            state = {
                'epoch': epoch,
                'current_step': current_step,
                'stage': model.training_stage,
                'glare_stage': model.glare_stage,
                'optimizer': model.G_optimizer.state_dict(),
                'scheduler': model.schedulers[0].state_dict(),
                'min_loss': min_loss,
                'best_epoch': best_epoch,
            }
            torch.save(state, state_path + '.tmp')
            os.replace(state_path + '.tmp', state_path)

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
