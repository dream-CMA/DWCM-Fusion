import argparse

import cv2
import numpy as np
import os
import time
import torch
from network_WMamba import WMamba as net
from utils1 import utils_image as util
from data.dataloder import Dataset as D
from torch.utils.data import DataLoader
from cut_recon import *
from utils1.utils_image import channel_convert

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str,
        default='./Model/M3FD_refine/models/')
    parser.add_argument('--model_number', type=str,default='14')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='exact checkpoint file, e.g. best.pt; overrides model_path/model_number')
    parser.add_argument('--ablation', type=str, default='dual_wavelet',
                        choices=sorted(net.VALID_ABLATIONS),
                        help='network mode')
    parser.add_argument('--dataset', type=str, default='M3FD',
                        help='dataset label used in the output folder name')
    parser.add_argument('--data_root', type=str,
                        default='./datasets/M3FD_split/test',
                        help='actual test dataset root; contains infrared/visible')
    parser.add_argument('--A_dir', type=str, default='ir',
                        help='input test ir image name')
    parser.add_argument('--B_dir', type=str, default='vi',
                        help='input test vi image name')
    parser.add_argument('--in_channel', type=int, default=1, help='3 means color image and 1 means gray image')
    parser.add_argument('--crop_size', type=int, default=128, help='size of image block')
    parser.add_argument('--only', type=str, default=None, help='test one image by filename stem')
    parser.add_argument('--tile_batch', type=int, default=1, help='tiles per model forward pass')
    parser.add_argument('--ir_border_blend', type=int, default=0,
                        help='blend unreliable IR bottom/right border toward visible luminance')
    parser.add_argument('--glare_strength', type=float, default=1.0,
                        help='inference strength of the trained road-glare gate')
    args = parser.parse_args()
    if args.tile_batch < 1 or args.ir_border_blend < 0 or args.glare_strength < 0:
        parser.error('--tile_batch must be positive; strengths must be nonnegative')
    if args.crop_size != 128:
        parser.error('--crop_size must be 128 for the fixed-size Mamba scan')

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for Mamba inference')
    device = torch.device('cuda')
    # set up model
    model_path = args.checkpoint or os.path.join(args.model_path, args.model_number + '_WMamba.pth')
    if not os.path.isfile(model_path):
        raise FileNotFoundError(model_path)
    print(f'loading model from {model_path}')
    model = define_model(args)
    model.eval()
    model = model.to(device)

    save_dir= setup(args)

    dataset_root = os.path.abspath(os.path.expanduser(args.data_root))
    a_dir = os.path.join(dataset_root, args.A_dir)
    b_dir = os.path.join(dataset_root, args.B_dir)

    print('=' * 72)
    print('Dataset root : {}'.format(dataset_root))
    print('IR directory : {}'.format(a_dir))
    print('VI directory : {}'.format(b_dir))
    print('IR border blend width : {}'.format(args.ir_border_blend))
    print('Glare suppression strength : {}'.format(args.glare_strength))
    print('Output directory : {}'.format(os.path.abspath(save_dir)))
    print('=' * 72)

    if not os.path.isdir(a_dir):
        raise FileNotFoundError('Infrared directory does not exist: {}'.format(a_dir))
    if not os.path.isdir(b_dir):
        raise FileNotFoundError('Visible directory does not exist: {}'.format(b_dir))
    os.makedirs(save_dir, exist_ok=True)
    vi_channels = 3
    test_set = D(a_dir, b_dir, ir_channels=1,vi_channels=vi_channels)
    if args.only:
        test_set.paths_A = [p for p in test_set.paths_A
                            if os.path.splitext(os.path.basename(p))[0] == args.only]
        test_set.paths_B = [p for p in test_set.paths_B
                            if os.path.splitext(os.path.basename(p))[0] == args.only]
        if len(test_set.paths_A) != 1 or len(test_set.paths_B) != 1:
            raise ValueError('Expected one IR/VI pair named {}'.format(args.only))
    test_loader = DataLoader(test_set, batch_size=1,
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
    t = []
    for i, test_data in enumerate(test_loader):
        name=os.path.splitext(os.path.basename(test_set.paths_A[i]))[0]
        img_a = test_data['A'].to(device) #[1,1,480,640]
        img_b = test_data['B'].to(device)
        h, w = img_a.shape[-2:]
        rows = torch.arange(h, device=device, dtype=img_a.dtype).view(1, 1, h, 1)
        road_prior = ((rows / h - 0.45) / 0.15).clamp(0, 1).mul(args.glare_strength)
        road_prior = road_prior.expand(1, 1, h, w)
        img_b_uv = test_data['img_B_uv']
        start = time.time()
        with torch.no_grad():
            if args.ir_border_blend:
                blended = blend_ir_border(img_a, img_b, args.ir_border_blend)
                change = (blended - img_a).abs().mean().item()
                print('IR input mean absolute change : {:.6f}'.format(change))
                if change == 0:
                    raise RuntimeError('IR border blend did not change the input')
                img_a = blended
            #image block test
            crop_size = args.crop_size
            img_a_crop,pada_H,pada_W = crop_image_overlap(img_a,(crop_size,crop_size))
            img_b_crop,padb_H,padb_W = crop_image_overlap(img_b,(crop_size,crop_size))
            road_crop,_,_ = crop_image_overlap(road_prior,(crop_size,crop_size))
            output_crop = torch.zeros_like(img_a_crop)
            for ii in range(0, img_a_crop.shape[0], args.tile_batch):
                end_ii = ii + args.tile_batch
                output_crop[ii:end_ii] = test_vim(img_a_crop[ii:end_ii], img_b_crop[ii:end_ii], road_crop[ii:end_ii], model)
            output = recon_image_overlap(output_crop, img_a, (crop_size, crop_size), pada_H, pada_W)
            output = output.detach()[0].float().cpu()
        output = util.tensor2uint(output)

        if vi_channels == 3:
            output = np.expand_dims(output, axis=2)
            img_b_uv = img_b_uv[0].numpy().astype(np.uint8)
            if output.shape[:2] != img_b_uv.shape[:2]:
                raise ValueError("Y channel and UV channels must have the same height and width.")
            img_yuv = cv2.merge((output, img_b_uv[:, :, 0], img_b_uv[:, :, 1]))
            #print(img_yuv.shape)
            output = cv2.cvtColor(img_yuv, cv2.COLOR_YCrCb2RGB)
        end = time.time()
        save_name = os.path.join(save_dir, name+'.bmp')
        util.imsave(output, save_name)
        print("[{}/{}]  Saving fused image to : {}, Processing time is {:4f} s".format(i+1, len(test_loader), save_name, end - start))
        t.append(end - start)
    print("mean:%s, std: %s" % (np.mean(t), np.std(t)))
    
def define_model(args):
    model = net(in_chans=args.in_channel, embed_dim=192, ablation=args.ablation)
    param_key_g = 'params'
    model_path = args.checkpoint or os.path.join(args.model_path, args.model_number + '_WMamba.pth')
    pretrained_model = torch.load(model_path, map_location='cpu')
    model.load_state_dict(pretrained_model[param_key_g] if param_key_g in pretrained_model.keys() else pretrained_model, strict=True)
    return model

def setup(args):
    model_tag = os.path.splitext(os.path.basename(args.checkpoint))[0] if args.checkpoint else args.model_number
    save_dir = f'./results/{args.dataset}_{model_tag}'
    return save_dir

def test_vim(img_a, img_b, road_prior, model):
    output = model(img_a, img_b, road_prior)
    return output


def blend_ir_border(ir, vi, width):
    h, w = ir.shape[-2:]
    if width >= min(h, w):
        raise ValueError('--ir_border_blend must be smaller than image height and width')
    rows = torch.arange(h - 1, -1, -1, device=ir.device, dtype=ir.dtype)
    cols = torch.arange(w - 1, -1, -1, device=ir.device, dtype=ir.dtype)
    keep = torch.minimum(rows[:, None], cols[None, :]).div(width).clamp(0, 1)
    keep = keep * keep * (3 - 2 * keep)
    return vi + keep[None, None] * (ir - vi)

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
