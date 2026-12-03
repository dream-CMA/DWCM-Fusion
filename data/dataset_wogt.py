import os.path
import random
import numpy as np
import torch
import torch.utils.data as data
import utils1.utils_image as util
import cv2


class Dataset(data.Dataset): 
    """
    # -----------------------------------------
    # Get L/H for denosing on AWGN with fixed sigma.
    # Only dataroot_H is needed.
    # -----------------------------------------
    # e.g., DnCNN
    # -----------------------------------------
    """
    def __init__(self, opt):
        super(Dataset, self).__init__()
        # print('Dataset: MEF for Multi-exposure Image Fusion.')
        self.opt = opt
        self.n_channels = opt['n_channels'] if opt['n_channels'] else 3
        self.patch_size = opt['resize_size'] if opt['resize_size'] else 64
        self.crop_size = opt['crop_size'] if opt['crop_size'] else 64
        self.sigma = opt['sigma'] if opt['sigma'] else 25
        self.sigma_test = opt['sigma_test'] if opt['sigma_test'] else self.sigma

        # ------------------------------------
        # get path of H
        # return None if input is None
        # ------------------------------------
        def paired_paths(root_a, root_b):
            paths_a = util.get_image_paths(root_a)
            paths_b = util.get_image_paths(root_b)
            def by_stem(paths, root):
                indexed = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
                if len(indexed) != len(paths):
                    raise ValueError('Duplicate image stems in {}'.format(root))
                return indexed
            a = by_stem(paths_a, root_a)
            b = by_stem(paths_b, root_b)
            if not a or a.keys() != b.keys():
                raise ValueError('IR/VI image names do not match: {} vs {}'.format(
                    root_a, root_b))
            return [(a[name], b[name]) for name in sorted(a)]

        msrs = [] if opt.get('m3fd_only', False) else paired_paths(
            opt['dataroot_A'], opt['dataroot_B'])
        m3fd = paired_paths(opt['m3fd_ir'], opt['m3fd_vi'])
        label_root = opt['m3fd_labels']
        if not os.path.isdir(label_root):
            raise FileNotFoundError('M3FD label directory does not exist: {}'.format(label_root))
        m3fd = [(a, b, os.path.join(label_root, os.path.splitext(os.path.basename(a))[0] + '.txt'))
                for a, b in m3fd]
        missing = [label for _, _, label in m3fd if not os.path.isfile(label)]
        if missing:
            raise FileNotFoundError('M3FD label missing: {}'.format(missing[0]))
        self.pairs = [(a, b, None) for a, b in msrs] + m3fd
        print('Training pairs: unlabeled {}, labeled {} {}'.format(
            len(msrs), opt.get('labeled_dataset_name', 'M3FD'), len(m3fd)))

    def __getitem__(self, index):

        # ------------------------------------
        # get under-exposure image, over-exposure image
        # and norm-exposure image
        # ------------------------------------
        # print('input channels:', self.n_channels)
        A_path, B_path, label_path = self.pairs[index]
        img_A,_ = util.imread_uint(A_path, self.n_channels)
        img_B,_ = util.imread_uint(B_path, self.n_channels)
        if img_A.shape != img_B.shape:
            raise ValueError('IR/VI image shapes differ: {} and {}'.format(A_path, B_path))

        if self.opt['phase'] == 'train': 
            """
            # --------------------------------
            # get under/over/norm patch pairs
            # --------------------------------
            """
            H, W, _ = img_A.shape
            object_mask = np.zeros((H, W), dtype=np.float32)
            object_weight = np.zeros((H, W), dtype=np.float32)
            road_prior = np.zeros((H, W), dtype=np.float32)
            objects = []
            if label_path:
                road_prior[:] = np.clip((np.arange(H, dtype=np.float32)[:, None] / H - 0.45) / 0.15, 0, 1)
                with open(label_path, 'r') as label_file:
                    for line in label_file:
                        fields = line.split()
                        if len(fields) != 5:
                            continue
                        class_id, x, y, bw, bh = map(float, fields)
                        if class_id not in (0, 1):
                            continue
                        x0 = max(0, int((x - bw / 2) * W) - 4)
                        y0 = max(0, int((y - bh / 2) * H) - 4)
                        x1 = min(W, int((x + bw / 2) * W) + 5)
                        y1 = min(H, int((y + bh / 2) * H) + 5)
                        if x1 <= x0 or y1 <= y0:
                            continue
                        class_weight = 2.0 if int(class_id) == 0 else 1.0
                        object_mask[y0:y1, x0:x1] = 1.0
                        object_weight[y0:y1, x0:x1] = np.maximum(
                            object_weight[y0:y1, x0:x1], class_weight)
                        objects.append((x0, y0, x1, y1))
            # --------------------------------
            # randomly crop the patch
            # --------------------------------
            #随机裁剪
            max_h = max(0, H - self.crop_size)
            max_w = max(0, W - self.crop_size)
            if objects and random.random() < 0.5:
                x0, y0, x1, y1 = random.choice(objects)
                center_x = (x0 + x1) // 2
                center_y = (y0 + y1) // 2
                jitter = self.crop_size // 8
                rnd_h = min(max(center_y - self.crop_size // 2 + random.randint(-jitter, jitter), 0), max_h)
                rnd_w = min(max(center_x - self.crop_size // 2 + random.randint(-jitter, jitter), 0), max_w)
            else:
                road_start = min(max_h, max(0, int(0.45 * H) - self.crop_size // 2))
                rnd_h = random.randint(road_start, max_h) if max_h >= road_start else max_h
                rnd_w = random.randint(0, max_w)
            patch_A = img_A[rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size,:]
            patch_B = img_B[rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size,:]
            patch_object = object_mask[rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
            patch_weight = object_weight[rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]
            patch_road = road_prior[rnd_h:rnd_h + self.crop_size, rnd_w:rnd_w + self.crop_size]

            # 使用cv2.resize对裁剪后的patch进行resize
            patch_A = cv2.resize(patch_A, (self.patch_size, self.patch_size), interpolation=cv2.INTER_LINEAR)
            patch_B = cv2.resize(patch_B, (self.patch_size, self.patch_size), interpolation=cv2.INTER_LINEAR)
            patch_object = cv2.resize(patch_object, (self.patch_size, self.patch_size), interpolation=cv2.INTER_NEAREST)
            patch_weight = cv2.resize(patch_weight, (self.patch_size, self.patch_size), interpolation=cv2.INTER_NEAREST)
            patch_road = cv2.resize(patch_road, (self.patch_size, self.patch_size), interpolation=cv2.INTER_LINEAR)
            soft_object = cv2.GaussianBlur(patch_object, (9, 9), 2.0)
            soft_weight = cv2.GaussianBlur(patch_weight, (9, 9), 2.0)
            patch_object = np.maximum(patch_object, soft_object).clip(0, 1)
            patch_weight = np.maximum(patch_weight, soft_weight).clip(0, 2)
            # --------------------------------
            # augmentation - flip, rotate
            # --------------------------------
            if random.random() < 0.5:
                patch_A = np.flip(patch_A, axis=1).copy()
                patch_B = np.flip(patch_B, axis=1).copy()
                patch_object = np.flip(patch_object, axis=1).copy()
                patch_weight = np.flip(patch_weight, axis=1).copy()
                patch_road = np.flip(patch_road, axis=1).copy()
            img_A = util.uint2tensor3(patch_A)
            img_B = util.uint2tensor3(patch_B)

            return {'A': img_A, 'B': img_B,
                    'object_mask': torch.from_numpy(np.ascontiguousarray(patch_object[None])).float(),
                    'object_weight': torch.from_numpy(np.ascontiguousarray(patch_weight[None])).float(),
                    'road_prior': torch.from_numpy(np.ascontiguousarray(patch_road[None])).float(),
                    'has_labels': torch.tensor(float(label_path is not None)),
                    'A_path': A_path, 'B_path': B_path}

        else: 
            """
            # --------------------------------
            # get under/over/norm image pairs
            # --------------------------------
            """
            img_A = util.uint2single(img_A)
            img_B = util.uint2single(img_B)

            # --------------------------------
            # HWC to CHW, numpy to tensor
            # --------------------------------
            img_A = util.single2tensor3(img_A)
            img_B = util.single2tensor3(img_B)

            return {'A': img_A, 'B': img_B, 'A_path': A_path, 'B_path': B_path}

    def __len__(self):
        return len(self.pairs)
