from collections import OrderedDict
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.optim import Adam
import argparse

from select_network import define_G
from model_base import ModelBase
import os

from torch.utils.tensorboard import SummaryWriter
from utils1.utils_regularizers import regularizer_orth, regularizer_clip


class ModelPlain(ModelBase):
    """Train with pixel loss"""
    def __init__(self, opt):
        super(ModelPlain, self).__init__(opt)
        # ------------------------------------
        # define network
        # ------------------------------------
        self.opt_train = self.opt['train']    # training option
        self.netG = define_G(opt)
        self.netG = self.model_to_device(self.netG)

        if self.opt_train['E_decay'] > 0:
            self.netE = define_G(opt).to(self.device).eval()
        # ------------------------------------
        # Define Tensorboard 
        # ------------------------------------
        #创建tensorboard路径 利用summarywriter记录训练过程中的数据
        tensorboard_path = os.path.join(self.opt['path']['tensorboard'], 'Tensorboard')
        print(tensorboard_path)
        os.makedirs(tensorboard_path, exist_ok=True)
        self.writer = SummaryWriter(tensorboard_path)

    """
    # ----------------------------------------
    # Preparation before training with data
    # Save model during training
    # ----------------------------------------
    """

    # ----------------------------------------
    # initialize training
    # ----------------------------------------
    def init_train(self, resume_state=None):
        self.glare_stage = False
        pretrained = self.opt['path']['pretrained_netG']
        if pretrained:
            state = torch.load(pretrained, map_location='cpu')
            state = state['params'] if 'params' in state else state
            missing, unexpected = self.get_bare_model(self.netG).load_state_dict(state, strict=False)
            allowed = ('glare_head.', 'object_head.')
            if unexpected or any(not key.startswith(allowed) for key in missing):
                raise RuntimeError('Unexpected checkpoint keys: missing={}, extra={}'.format(missing, unexpected))
            print('Loaded base checkpoint; initialized glare head: {}'.format(pretrained))
            if self.opt_train['E_decay'] > 0:
                self.netE.load_state_dict(self.get_bare_model(self.netG).state_dict())
        self.netG.train()                     # set training mode,for BN
        self.define_loss()                    # define loss
        self.step_counter = 0
        self.log_dict = OrderedDict()         # log
        if resume_state is not None and resume_state['stage'] == 'joint':
            self.start_joint_stage()
        elif self.opt_train.get('head_epochs', 0) > 0:
            self.start_head_stage()
        else:
            self.training_stage = 'full'
            self.define_optimizer()
            self.define_scheduler()
        if resume_state is not None:
            if resume_state['stage'] != self.training_stage:
                raise RuntimeError('Training stage differs from the saved checkpoint')
            self.G_optimizer.load_state_dict(resume_state['optimizer'])
            self.schedulers[0].load_state_dict(resume_state['scheduler'])
            self.glare_stage = resume_state['glare_stage']

    def _set_trainable(self, prefixes):
        selected = []
        for name, param in self.get_bare_model(self.netG).named_parameters():
            trainable = any(name.startswith(prefix) for prefix in prefixes)
            param.requires_grad_(trainable)
            if trainable:
                selected.append(name)
        if not selected:
            raise RuntimeError('No trainable parameters selected for {}'.format(prefixes))
        return selected

    def _stage_optimizer(self, body_prefixes, head_lr, stage_epochs):
        selected = self._set_trainable(
            tuple(body_prefixes) + ('glare_head.', 'object_head.'))
        body_params, head_params = [], []
        for name, param in self.get_bare_model(self.netG).named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(('glare_head.', 'object_head.')):
                head_params.append(param)
            else:
                body_params.append(param)
        if not head_params:
            raise RuntimeError('Glare and object heads must be trainable')
        groups = []
        if body_params:
            groups.append({'params': body_params,
                           'lr': self.opt_train['G_optimizer_lr']})
        groups.append({'params': head_params, 'lr': head_lr})
        self.G_optimizer = Adam(groups, weight_decay=0)
        self.schedulers = [lr_scheduler.CosineAnnealingLR(
            self.G_optimizer, T_max=max(1, stage_epochs))]
        self._gradient_check_pending = True
        print('{} trainable tensors: {}'.format(self.training_stage, len(selected)))

    def start_head_stage(self):
        self.glare_stage = True
        self.training_stage = 'head'
        self._stage_optimizer(
            (), self.opt_train['head_lr'], self.opt_train['head_epochs'])
        print('Head stage: optimizing glare and object heads')

    def start_joint_stage(self):
        self.glare_stage = True
        self.training_stage = 'joint'
        self._stage_optimizer(
            ('aux_wavelet.', 'upsample.', 'conv_re_'),
            self.opt_train['joint_head_lr'],
            self.opt_train['joint_epochs'])
        print('Joint stage: optimizing post-fusion reconstruction and heads')

    def start_glare_stage(self):
        self.start_joint_stage()

    # ----------------------------------------
    # define loss
    # ----------------------------------------
    def define_loss(self):
        G_lossfn_type = self.opt_train['G_lossfn_type']
        if G_lossfn_type == 'vif':
            from models.loss_vif import fusion_loss_vif
            self.G_lossfn = fusion_loss_vif(
                ablation=self.opt.get('ablation') or 'full',
                use_freq_loss=self.opt_train.get('use_freq_loss', False),
                lambda_freq=self.opt_train.get('lambda_freq', 1.0),
                lambda_vif=self.opt_train.get('lambda_vif', 0.3)
            ).to(self.device)
        else:
            raise NotImplementedError('Loss type [{:s}] is not found.'.format(G_lossfn_type))
        self.G_lossfn_weight = self.opt_train['G_lossfn_weight']

    # ----------------------------------------
    # define optimizer
    # ----------------------------------------
    def define_optimizer(self):
        G_optim_params = []
        glare_params = []
        for k, v in self.netG.named_parameters():
            if v.requires_grad:
                (glare_params if k.startswith(('glare_head.', 'object_head.',
                                               'module.glare_head.', 'module.object_head.'))
                 else G_optim_params).append(v)
            else:
                print('Params [{:s}] will not optimize.'.format(k))
        self.G_optimizer = Adam([
            {'params': G_optim_params, 'lr': self.opt_train['G_optimizer_lr']},
            {'params': glare_params, 'lr': self.opt_train['glare_head_lr']},
        ], weight_decay=0)

    def define_scheduler(self):
        self.schedulers.append(lr_scheduler.CosineAnnealingLR(self.G_optimizer,T_max=self.opt_train['epoch']))
    """
    # ----------------------------------------
    # Optimization during training with data
    # Testing/evaluation
    # ----------------------------------------
    """

    # ----------------------------------------
    # feed under/over data
    # ----------------------------------------
    def feed_data(self, data, need_GT=False, phase='test'):
        self.A = data['A'].to(self.device)
        self.B = data['B'].to(self.device)
        self.object_mask = data['object_mask'].to(self.device)
        self.object_weight = data.get('object_weight', data['object_mask']).to(self.device)
        self.road_prior = data['road_prior'].to(self.device)
        self.has_labels = data['has_labels'].to(self.device)
        if need_GT:
            self.GT = data['GT'].to(self.device)

    # ----------------------------------------
    # feed L to netG
    # ----------------------------------------
    def netG_forward(self, phase='test'):
        road_prior = self.road_prior if self.glare_stage else torch.zeros_like(self.road_prior)
        self.E, self.aux = self.netG(
            self.A, self.B, road_prior, return_aux=True)

    # ----------------------------------------
    # update parameters and get loss
    # ----------------------------------------
    def optimize_parameters(self, current_step):
        print(f"[Debug] Step {current_step} - Optimizing...")

        self.G_optimizer.zero_grad()
        self.netG_forward()
        G_lossfn_type = self.opt_train['G_lossfn_type']
        ## loss function
        if G_lossfn_type == 'vif':
            total_loss, components = self.G_lossfn(
                self.A,
                self.B,
                self.aux['base'],
                self.E,
                self.object_mask,
                self.object_weight,
                self.road_prior,
                self.aux['glare_map'],
                self.aux['object_map'],
                self.has_labels
            )

            G_loss = self.G_lossfn_weight * total_loss
        
            details = ' | '.join(
                '{}: {:.6f}'.format(k, v.item())
                for k, v in components.items())
            print('[Debug] Fusion Loss: {:.6f} | {}'.format(
                G_loss.item(), details))
        else:
            G_loss = self.G_lossfn_weight * self.G_lossfn(
                self.E,
                self.GT
            )

        # ------------------------------------
        # clip_grad
        # ------------------------------------
        # `clip_grad_norm` helps prevent the exploding gradient problem.
        G_loss.backward()

        head_before = {}
        if getattr(self, '_gradient_check_pending', False):
            for prefix in ('glare_head.', 'object_head.'):
                params = [p for name, p in self.get_bare_model(self.netG).named_parameters()
                          if name.startswith(prefix) and p.requires_grad]
                if not params or not any(p.grad is not None and p.grad.abs().sum().item() > 0
                                         for p in params):
                    raise RuntimeError('{} received no nonzero gradient'.format(prefix))
                head_before[prefix] = [(p, p.detach().clone()) for p in params]

        G_optimizer_clipgrad = self.opt_train['G_optimizer_clipgrad'] or 0
        if G_optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(self.netG.parameters(), max_norm=G_optimizer_clipgrad)
        self.G_optimizer.step()
        for prefix, params in head_before.items():
            if not any(not torch.equal(p, before) for p, before in params):
                raise RuntimeError('{} was not updated by the optimizer'.format(prefix))
        self._gradient_check_pending = False

        # ------------------------------------
        # regularizer
        # ------------------------------------
        G_regularizer_orthstep = self.opt_train['G_regularizer_orthstep'] if self.opt_train['G_regularizer_orthstep'] else 0
        if G_regularizer_orthstep > 0 and current_step % G_regularizer_orthstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_orth)
        G_regularizer_clipstep = self.opt_train['G_regularizer_clipstep'] if self.opt_train['G_regularizer_clipstep'] else 0
        if G_regularizer_clipstep > 0 and current_step % G_regularizer_clipstep == 0 and current_step % self.opt['train']['checkpoint_save'] != 0:
            self.netG.apply(regularizer_clip)

        self.log_dict['Fusion_loss'] = G_loss.item()

        if G_lossfn_type == 'vif':
            for name, value in components.items():
                self.log_dict[name] = value.item()

        self.writer.add_scalar(
            'Loss/Fusion_loss',
            self.log_dict['Fusion_loss'],
            current_step
        )

        if G_lossfn_type == 'vif':
            for name, value in components.items():
                self.writer.add_scalar('Loss/{}'.format(name), value.item(), current_step)
        if self.opt_train['E_decay'] > 0:
            self.update_E(self.opt_train['E_decay'])

        #记录训练过程中的图像
        if G_lossfn_type == 'vif':
            if self.step_counter % 100 == 0:
                self.writer.add_image('ir_image', self.A[0],global_step=self.step_counter)
                self.writer.add_image('vi_image', self.B[0],global_step=self.step_counter)
                self.writer.add_image('fused_image', self.E[0],global_step=self.step_counter)
            self.step_counter += 1

    # ----------------------------------------
    # get log_dict
    # ----------------------------------------
    def current_log(self):
        return self.log_dict
