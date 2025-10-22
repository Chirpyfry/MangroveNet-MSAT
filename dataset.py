import numpy as np
import os
from torch.utils.data import Dataset
import torch
from pointnet_util import farthest_point_sample, pc_normalize,farthest_point_single_sample,uniform_sample
import json


class ModelNetDataLoader(Dataset):
    def __init__(self, root, npoint=1024, split='train', uniform=False, normal_channel=True, cache_size=15000):
        self.root = root
        self.npoints = npoint
        self.uniform = uniform
        self.catfile = os.path.join(self.root, 'modelnet10_shape_names.txt')

        self.cat = [line.rstrip() for line in open(self.catfile)]
        self.classes = dict(zip(self.cat, range(len(self.cat))))
        self.normal_channel = normal_channel

        shape_ids = {}
        shape_ids['train'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet10_train.txt'))]
        shape_ids['test'] = [line.rstrip() for line in open(os.path.join(self.root, 'modelnet10_test.txt'))]

        assert (split == 'train' or split == 'test')
        shape_names = ['_'.join(x.split('_')[0:-1]) for x in shape_ids[split]]
        # list of (shape_name, shape_txt_file_path) tuple
        self.datapath = [(shape_names[i], os.path.join(self.root, shape_names[i], shape_ids[split][i]) + '.txt') for i
                         in range(len(shape_ids[split]))]
        from random import shuffle
        
        
        # shuffle(self.datapath)

        # np.loadtxt(self.datapath[1][1], delimiter=',').astype(np.float32).shape[0]
        # new_datapath = [fn for fn in self.datapath[:] if np.loadtxt(fn[1], delimiter=',').astype(np.float32).shape[0] >512]
        
        # self.datapath=new_datapath
        print('The size of %s data is %d'%(split,len(self.datapath)))

        self.cache_size = cache_size  # how many data points to cache in memory
        self.cache = {}  # from index to (point_set, cls) tuple

    def __len__(self):
        return len(self.datapath)

    def _get_item(self, index):
        if index in self.cache:
            point_set, cls = self.cache[index]
        else:
            fn = self.datapath[index]
            cls = self.classes[self.datapath[index][0]]
            cls = np.array([cls]).astype(np.int32)
            point_set = np.loadtxt(fn[1], delimiter=',').astype(np.float32)
            
            # 添加数据维度验证
            if point_set.ndim != 2:
                raise ValueError(f"数据文件 {fn[1]} 的维度错误: 期望2维数组，实际得到{point_set.ndim}维")
            
            # 验证特征维度
            feature_dim = point_set.shape[1]
            if self.normal_channel:
                # 期望6维数据 (x, y, z, r, g, b)
                if feature_dim != 6:
                    raise ValueError(f"数据文件 {fn[1]} 的特征维度错误: 期望6维(XYZ+RGB)，实际得到{feature_dim}维")
            else:
                # 期望至少3维数据 (x, y, z)，可能有更多维度
                if feature_dim < 3:
                    raise ValueError(f"数据文件 {fn[1]} 的特征维度错误: 至少需要3维(XYZ)，实际得到{feature_dim}维")
                elif feature_dim > 6:
                    print(f"警告: 数据文件 {fn[1]} 有{feature_dim}维特征，将只使用前3维(XYZ)")
            
            # if self.uniform:
                
            #     # point_set=torch.Tensor(point_set).to('cuda')
            #     point_set = uniform_sample(point_set, self.npoints)
            # else:
            #     point_set = point_set[0:self.npoints,:]
           
            point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

            if not self.normal_channel:
                point_set = point_set[:, 0:3]

            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls)
        # print(point_set.shape)
        return point_set, cls

    def __getitem__(self, index):
        return self._get_item(index)

class MangroveDataset(Dataset):
    def __init__(self, root, npoint=1024, split='train', uniform=False, normal_channel=True, cache_size=15000):
        self.root = root
        self.npoints = npoint
        self.uniform = uniform
        self.catfile = os.path.join(self.root, 'mangrove_shape_names.txt')

        self.cat = [line.rstrip() for line in open(self.catfile)]
        self.classes = dict(zip(self.cat, range(len(self.cat))))
        self.normal_channel = normal_channel

        shape_ids = {}
        shape_ids['train'] = [line.rstrip() for line in open(os.path.join(self.root, 'mangrove_train.txt'))]
        shape_ids['test'] = [line.rstrip() for line in open(os.path.join(self.root, 'mangrove_test.txt'))]

        assert (split == 'train' or split == 'test')
        shape_names = ['_'.join(x.split('_')[0:-1]) for x in shape_ids[split]]
        # list of (shape_name, shape_txt_file_path) tuple
        self.datapath = [(shape_names[i], os.path.join(self.root, shape_names[i], shape_ids[split][i]) + '.txt') for i
                         in range(len(shape_ids[split]))]
        from random import shuffle
        
        
        # shuffle(self.datapath)

        # np.loadtxt(self.datapath[1][1], delimiter=',').astype(np.float32).shape[0]
        # new_datapath = [fn for fn in self.datapath[:] if np.loadtxt(fn[1], delimiter=',').astype(np.float32).shape[0] >512]
        
        # self.datapath=new_datapath
        print('The size of %s data is %d'%(split,len(self.datapath)))

        self.cache_size = cache_size  # how many data points to cache in memory
        self.cache = {}  # from index to (point_set, cls) tuple

    def __len__(self):
        return len(self.datapath)

    def _get_item(self, index):
        if index in self.cache:
            point_set, cls = self.cache[index]
        else:
            fn = self.datapath[index]
            cls = self.classes[self.datapath[index][0]]
            cls = np.array([cls]).astype(np.int32)
            point_set = np.loadtxt(fn[1], delimiter=',').astype(np.float32)
            
            # 添加数据维度验证
            if point_set.ndim != 2:
                raise ValueError(f"数据文件 {fn[1]} 的维度错误: 期望2维数组，实际得到{point_set.ndim}维")
            
            # 验证特征维度
            feature_dim = point_set.shape[1]
            if self.normal_channel:
                # 期望6维数据 (x, y, z, r, g, b)
                if feature_dim != 6:
                    raise ValueError(f"数据文件 {fn[1]} 的特征维度错误: 期望6维(XYZ+RGB)，实际得到{feature_dim}维")
            else:
                # 期望至少3维数据 (x, y, z)，可能有更多维度
                if feature_dim < 3:
                    raise ValueError(f"数据文件 {fn[1]} 的特征维度错误: 至少需要3维(XYZ)，实际得到{feature_dim}维")
                elif feature_dim > 6:
                    print(f"警告: 数据文件 {fn[1]} 有{feature_dim}维特征，将只使用前3维(XYZ)")
            
            # if self.uniform:
                
            #     # point_set=torch.Tensor(point_set).to('cuda')
            #     point_set = uniform_sample(point_set, self.npoints)
            # else:
            #     point_set = point_set[0:self.npoints,:]
         # 检查原始点数
            num_raw_points = len(point_set)

            if num_raw_points == self.npoints:
                # 1. 点数刚刚好，什么都不用做
                pass
            elif num_raw_points > self.npoints:
                # 2. 点数太多，需要"下采样" (Downsampling)
                #    这里我们使用随机选择的方式，您也可以换成 farthest_point_sample
                choice = np.random.choice(num_raw_points, self.npoints, replace=False)
                point_set = point_set[choice, :]
            else: # num_raw_points < self.npoints
                # 3. 点数不够，需要"上采样" (Upsampling)
                #    通过随机复制来补足缺少的点
                choice = np.random.choice(num_raw_points, self.npoints, replace=True)
                point_set = point_set[choice, :]
            point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

            if not self.normal_channel:
                point_set = point_set[:, 0:3]

            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls)
        # print(point_set.shape)
        return point_set, cls

    def __getitem__(self, index):
        return self._get_item(index)


class PartNormalDataset(Dataset):
    def __init__(self, root='./data/shapenetcore_partanno_segmentation_benchmark_v0_normal', npoints=2500, split='train', class_choice=None, normal_channel=False):
        self.npoints = npoints
        self.root = root
        self.catfile = os.path.join(self.root, 'synsetoffset2category.txt')
        self.cat = {}
        self.normal_channel = normal_channel


        with open(self.catfile, 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.cat[ls[0]] = ls[1]
        self.cat = {k: v for k, v in self.cat.items()}
        self.classes_original = dict(zip(self.cat, range(len(self.cat))))

        if not class_choice is  None:
            self.cat = {k:v for k,v in self.cat.items() if k in class_choice}
        # print(self.cat)

        self.meta = {}
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_train_file_list.json'), 'r') as f:
            train_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_val_file_list.json'), 'r') as f:
            val_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_test_file_list.json'), 'r') as f:
            test_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        for item in self.cat:
            # print('category', item)
            self.meta[item] = []
            dir_point = os.path.join(self.root, self.cat[item])
            fns = sorted(os.listdir(dir_point))
            # print(fns[0][0:-4])
            if split == 'trainval':
                fns = [fn for fn in fns if ((fn[0:-4] in train_ids) or (fn[0:-4] in val_ids))]
            elif split == 'train':
                fns = [fn for fn in fns if fn[0:-4] in train_ids]
            elif split == 'val':
                fns = [fn for fn in fns if fn[0:-4] in val_ids]
            elif split == 'test':
                fns = [fn for fn in fns if fn[0:-4] in test_ids]
            else:
                print('Unknown split: %s. Exiting..' % (split))
                exit(-1)

            # print(os.path.basename(fns))
            for fn in fns:
                token = (os.path.splitext(os.path.basename(fn))[0])
                self.meta[item].append(os.path.join(dir_point, token + '.txt'))

        self.datapath = []
        for item in self.cat:
            for fn in self.meta[item]:
                self.datapath.append((item, fn))

        self.classes = {}
        for i in self.cat.keys():
            self.classes[i] = self.classes_original[i]

        # Mapping from category ('Chair') to a list of int [10,11,12,13] as segmentation labels
        self.seg_classes = {'Earphone': [16, 17, 18], 'Motorbike': [30, 31, 32, 33, 34, 35], 'Rocket': [41, 42, 43],
                            'Car': [8, 9, 10, 11], 'Laptop': [28, 29], 'Cap': [6, 7], 'Skateboard': [44, 45, 46],
                            'Mug': [36, 37], 'Guitar': [19, 20, 21], 'Bag': [4, 5], 'Lamp': [24, 25, 26, 27],
                            'Table': [47, 48, 49], 'Airplane': [0, 1, 2, 3], 'Pistol': [38, 39, 40],
                            'Chair': [12, 13, 14, 15], 'Knife': [22, 23]}

        # for cat in sorted(self.seg_classes.keys()):
        #     print(cat, self.seg_classes[cat])

        self.cache = {}  # from index to (point_set, cls, seg) tuple
        self.cache_size = 20000


    def __getitem__(self, index):
        if index in self.cache:
            point_set, cls, seg = self.cache[index]
        else:
            fn = self.datapath[index]
            cat = self.datapath[index][0]
            cls = self.classes[cat]
            cls = np.array([cls]).astype(np.int32)
            data = np.loadtxt(fn[1]).astype(np.float32)
            if not self.normal_channel:
                point_set = data[:, 0:3]
            else:
                point_set = data[:, 0:6]
            seg = data[:, -1].astype(np.int32)
            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls, seg)
        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

        choice = np.random.choice(len(seg), self.npoints, replace=True)
        # resample
        point_set = point_set[choice, :]
        seg = seg[choice]

        return point_set, cls, seg

    def __len__(self):
        return len(self.datapath)


if __name__ == '__main__':
    data = ModelNetDataLoader('modelnet40_normal_resampled/', split='train', uniform=False, normal_channel=True)
    DataLoader = torch.utils.data.DataLoader(data, batch_size=12, shuffle=True)
    for point,label in DataLoader:
        print(point.shape)
        print(label.shape)