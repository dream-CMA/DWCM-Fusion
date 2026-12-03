import os.path
import random
import numpy as np
import torch
import torch.utils.data as data
import utils1.utils_image as util


class Dataset(data.Dataset): 
    """
    # -----------------------------------------
    # Get L/H for denosing on AWGN with fixed sigma.
    # Only dataroot_H is needed.
    # -----------------------------------------
    # e.g., DnCNN
    # -----------------------------------------
    """
    def __init__(self, root_A, root_B, ir_channels, vi_channels):
        super(Dataset, self).__init__()
        # ------------------------------------
        # get path of H
        # return None if input is None
        # ------------------------------------
        self.paths_A = util.get_image_paths(root_A)
        self.paths_B = util.get_image_paths(root_B)
        def index_by_stem(paths, root):
            indexed = {os.path.splitext(os.path.basename(path))[0]: path for path in paths}
            if len(indexed) != len(paths):
                raise ValueError('Duplicate image stems in {}'.format(root))
            return indexed
        ir = index_by_stem(self.paths_A, root_A)
        vi = index_by_stem(self.paths_B, root_B)
        if not ir or ir.keys() != vi.keys():
            raise ValueError('IR/VI image names do not match: {} vs {}'.format(root_A, root_B))
        names = sorted(ir)
        self.paths_A = [ir[name] for name in names]
        self.paths_B = [vi[name] for name in names]
        self.irchannels = ir_channels
        self.vichannels = vi_channels

    def __getitem__(self, index):

        # ------------------------------------
        # get under-exposure image, over-exposure image
        # and norm-exposure image
        # ------------------------------------
        # print('input channels:', self.n_channels)
        A_path = self.paths_A[index]
        B_path = self.paths_B[index]
        img_A,_ = util.imread_uint(A_path, self.irchannels)
        img_B,img_B_uv = util.imread_uint(B_path, self.vichannels)
        if img_A.shape[:2] != img_B.shape[:2]:
            raise ValueError('IR/VI image dimensions differ: {} and {}'.format(A_path, B_path))
       
        """
        # --------------------------------
        # get testing image pairs
        # --------------------------------
        """
        img_A = util.uint2single(img_A)
        img_B = util.uint2single(img_B)
        # --------------------------------
        # HWC to CHW, numpy to tensor
        # --------------------------------
        img_A = util.single2tensor3(img_A)
        img_B = util.single2tensor3(img_B)

        return {'A': img_A, 'B': img_B, 'img_B_uv':img_B_uv, 'A_path': A_path, 'B_path': B_path}

    def __len__(self):
        return len(self.paths_A)
