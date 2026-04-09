
import numpy as np, torch
from torch.utils import data
import torch.nn.functional as F
from copy import deepcopy
from mmengine import MMLogger
logger = MMLogger.get_instance('genocc')
from . import OPENOCC_DATAWRAPPER
import random
import copy

@OPENOCC_DATAWRAPPER.register_module()
class tpvformer_dataset_nuscenes(data.Dataset):
    def __init__(
            self, 
            in_dataset, 
            phase='train', 
            random_replace=0.0,
        ):
        'Initialization'
        self.point_cloud_dataset = in_dataset
        self.phase = phase

        self.random_replace = random_replace
        self.classes_range = 16
        self.classes_upper = 100
        self.classes_lower = 20

        self.random_crop = True
        self.random_flip = True

    def __len__(self):
        return len(self.point_cloud_dataset)
    
    def to_tensor(self, imgs):
        imgs = np.stack(imgs).astype(np.float32)
        imgs = torch.from_numpy(imgs)
        imgs = imgs.permute(0, 3, 1, 2)
        return imgs
    
    def replace_with_prob(self, occ, prob=0.3):
        for i in range(self.classes_range):
            if random.random() < prob:
                new_value = random.randint(self.classes_lower, self.classes_upper)
                occ[occ == i] = new_value
        return occ

    def __getitem__(self, index):
        # occ, _, metas, _, _ = self.point_cloud_dataset[index]
        occ, metas, imgs = self.point_cloud_dataset[index]
        #### adapt to vae input
        if self.random_crop and random.random() < 0.8:
            padding = np.pad(occ, pad_width=((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant', constant_values=17)
            # Randomly crop back to original dimensions (200, 200)
            start_x = random.randint(0, 2)  # Because padding is 1 pixel on each side
            start_y = random.randint(0, 2)
            occ = padding[:, start_x:start_x+200, start_y:start_y+200, :]

        # Apply random flip
        # if self.random_flip and random.random() < 0.4:
        #     occ = occ[:, :, ::-1, :].copy()  # Flipping the (200, 200) dimensions
        
        occ = torch.from_numpy(occ)
        # if self.random_replace > 0:
        #     input = self.replace_with_prob(input, prob=self.random_replace)
        # # target = torch.from_numpy(target)
        
        # return occ, copy.deepcopy(occ), metas
        return occ, metas, imgs
        

def custom_collate_fn_temporal(data):
    data_tuple = []
    for i, item in enumerate(data[0]):
        if isinstance(item, torch.Tensor):
            data_tuple.append(torch.stack([d[i] for d in data]))
        elif isinstance(item, (dict, str)):
            data_tuple.append([d[i] for d in data])
        elif item is None:
            data_tuple.append(None)
        else:
            raise NotImplementedError
    return data_tuple
