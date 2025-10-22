import torch
import torch.nn as nn
import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from pointnet_util import farthest_point_sample, index_points, square_distance
import provider  # 导入数据增强模块


def sample_and_group(npoint, nsample, xyz, points):
    B, N, C = xyz.shape
    S = npoint 
    
    fps_idx = farthest_point_sample(xyz, npoint) # [B, npoint]

    new_xyz = index_points(xyz, fps_idx) 
    new_points = index_points(points, fps_idx)

    dists = square_distance(new_xyz, xyz)  # B x npoint x N
    idx = dists.argsort()[:, :, :nsample]  # B x npoint x K

    grouped_points = index_points(points, idx)
    grouped_points_norm = grouped_points - new_points.view(B, S, 1, -1)
    new_points = torch.cat([grouped_points_norm, new_points.view(B, S, 1, -1).repeat(1, 1, nsample, 1)], dim=-1)
    return new_xyz, new_points


class Local_op(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        b, n, s, d = x.size()  # torch.Size([32, 512, 32, 6]) 
        x = x.permute(0, 1, 3, 2)
        x = x.reshape(-1, d, s)
        batch_size, _, N = x.size()
        x = self.relu(self.bn1(self.conv1(x))) # B, D, N
        x = self.relu(self.bn2(self.conv2(x))) # B, D, N
        x = torch.max(x, 2)[0]
        x = x.view(batch_size, -1)
        x = x.reshape(b, n, -1).permute(0, 2, 1)
        return x


class SA_Layer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight 
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x_q = self.q_conv(x).permute(0, 2, 1) # b, n, c 
        x_k = self.k_conv(x)# b, c, n        
        x_v = self.v_conv(x)
        energy = x_q @ x_k # b, n, n 
        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdims=True))
        x_r = x_v @ attention # b, c, n 
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        x = x + x_r
        return x



class StackedAttention(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)

        self.sa1 = SA_Layer(channels)
        self.sa2 = SA_Layer(channels)
        self.sa3 = SA_Layer(channels)
        self.sa4 = SA_Layer(channels)

        self.relu = nn.ReLU()
        
    def forward(self, x):
        # 
        # b, 3, npoint, nsample  
        # conv2d 3 -> 128 channels 1, 1
        # b * npoint, c, nsample 
        # permute reshape
        batch_size, _, N = x.size()

        x = self.relu(self.bn1(self.conv1(x))) # B, D, N
        x = self.relu(self.bn2(self.conv2(x)))

        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)
        
        x = torch.cat((x1, x2, x3, x4), dim=1)

        return x

class LocalSA_Layer(nn.Module):
    def __init__(self, channels, nsample):
        super().__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.nsample = nsample
        self.softm = nn.Softmax(dim=-1)

    def forward(self, x, idx):
        
        x=x.permute(0,2,1)
        B, C, total_N = x.size()
        N = total_N - 1  # 假设最后一个点是类标记
        
        # 对于原点 0 到 N-1，使用局部注意力
        original_x = x[:, :, :N]
        k = self.k_conv(original_x)
        
        v = self.v_conv(original_x)
        q = self.q_conv(original_x).permute(0, 2, 1)  # [B, N, C_q]
        grouped_k_original = index_points(k.permute(0, 2, 1), idx)  # [B, N, K, C_k]
        grouped_v_original = index_points(v.permute(0, 2, 1), idx)  # [B, N, K, C_v]
        q_view_original = q[:, :, None, :]  # [B, N, 1, C_q]
        
        energy_original = torch.einsum('bnlc,bnkc->bnlk', q_view_original, grouped_k_original) .squeeze(2) # [B, N, K]
        attention_original = self.softm(energy_original)  # [B, N, K]
        x_r_original = torch.einsum('bnk,bnkc->bnc', attention_original, grouped_v_original)  # [B, N, C_v]

        # 对于类标记，点 N，使用全局注意力
        class_token_x = x[:, :, N].unsqueeze(2)  # [B, C, 1]
        k_class = self.k_conv(x)  # [B, C//4, total_N]
        v_class = self.v_conv(x)  # [B, C, total_N]
        q_class = self.q_conv(class_token_x).permute(0, 2, 1)  # [B, 1, C//4]
        
        energy_class = q_class @ k_class  # [B, 1, total_N]
        
        attention_class = self.softm(energy_class)  # [B, 1, total_N]
        # x_r_class = torch.einsum('b1n,bcn->bc', attention_class, v_class)  # [B, C]
        x_r_class = torch.einsum('bn,bcn->bc', attention_class.squeeze(1), v_class)
        # 组合
        x_r = torch.cat([x_r_original, x_r_class.unsqueeze(1)], dim=1)  # [B, total_N, C]
        x_r = x_r.permute(0, 2, 1)  # [B, C, total_N]
        x = x + x_r
        return x

    
class PointTransformerCls(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        output_channels = cfg.num_class
        d_points = cfg.input_dim
        self.input_dim = cfg.input_dim  # 保存输入维度用于验证
        self.conv1 = nn.Conv1d(d_points, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.gather_local_0 = Local_op(in_channels=128, out_channels=128)
        self.gather_local_1 = Local_op(in_channels=256, out_channels=256)
        self.pt_last = StackedAttention(channels=256)
        self.class_token = nn.Parameter(torch.randn(1, 1, 128))  # 用于 feature_0
        self.class_token_256 = nn.Parameter(torch.randn(1, 1, 256))  # 用于 feature_1
        self.sa_layer_feature0 = LocalSA_Layer(channels=128, nsample=32)
        self.sa_layer_feature1 = LocalSA_Layer(channels=256, nsample=32)

        self.relu = nn.ReLU()
        self.conv_fuse = nn.Sequential(nn.Conv1d(1280, 1024, kernel_size=1, bias=False),
                                   nn.BatchNorm1d(1024),
                                   nn.LeakyReLU(negative_slope=0.2))

        self.linear1 = nn.Linear(256, 128, bias=False)
        self.bn6 = nn.BatchNorm1d(128)
        self.dp1 = nn.Dropout(p=0.5)
        self.linear2 = nn.Linear(128, 64)
        self.bn7 = nn.BatchNorm1d(64)
        self.dp2 = nn.Dropout(p=0.5)
        self.linear3 = nn.Linear(64, output_channels)

        self.linear4 = nn.Linear(128, 256)
    
    def apply_data_augmentation(self, x, training=True):
        """
        应用数据增强策略
        Args:
            x: 输入点云数据 [B, N, C]
            training: 是否在训练模式
        Returns:
            增强后的点云数据
        """
        if not training:
            return x
            
        # 转换为numpy进行增强
        x_np = x.detach().cpu().numpy()
        
        # 应用四种增强策略
        # 1. 随机旋转
        if x_np.shape[-1] >= 3:
            x_np[:, :, :3] = provider.rotate_point_cloud(x_np[:, :, :3])
        
        # 2. 随机缩放
        if hasattr(provider, 'random_scale_point_cloud'):
            x_np[:, :, :3] = provider.random_scale_point_cloud(x_np[:, :, :3])
        
        # 3. 随机平移
        if hasattr(provider, 'shift_point_cloud'):
            x_np[:, :, :3] = provider.shift_point_cloud(x_np[:, :, :3])
        
        # 4. 随机点丢弃
        if hasattr(provider, 'random_point_dropout'):
            x_np = provider.random_point_dropout(x_np)
        
        return torch.from_numpy(x_np).to(x.device).float()
    
    def forward(self, x, return_features=False, apply_augmentation=False):
        
        # 验证输入维度
        if x.dim() != 3:
            raise ValueError(f"输入数据应为3维张量 (batch_size, num_points, features)，但得到 {x.dim()} 维")
        
        batch_size, num_points, input_dim = x.size()
        
        # 验证输入特征维度是否与配置匹配
        if input_dim != self.input_dim:
            raise ValueError(f"输入特征维度不匹配：期望 {self.input_dim} 维，但得到 {input_dim} 维")
        
        # 验证输入维度是否支持
        if input_dim not in [3, 6]:
            raise ValueError(f"不支持的输入维度：{input_dim}，仅支持3维（XYZ）或6维（XYZ+RGB）")
        
        # 应用数据增强（如果需要且在训练模式）
        if apply_augmentation and self.training:
            x = self.apply_data_augmentation(x, training=True)
        
        # torch.Size([32, 128, 6])
        xyz = x[..., :3]
        x = x.permute(0, 2, 1)
        batch_size, _, _ = x.size()
        x = self.relu(self.bn1(self.conv1(x))) # B, D, N
        x = self.relu(self.bn2(self.conv2(x))) # B, D, N
        
        
        x = x.permute(0, 2, 1)
        new_xyz, new_feature = sample_and_group(npoint=512, nsample=32, xyz=xyz, points=x)         
        feature_0 = self.gather_local_0(new_feature)
        feature = feature_0.permute(0, 2, 1)
        idx_0 = new_feature[:, :, :, 0].argsort(dim=2)[:, :, :32]  # 假设从 new_feature 获取 idx
        B, C0, N0 = feature_0.size()
        class_token = self.class_token.expand(B, 1, C0).permute(0, 2, 1)
        
        
        feature_0_with_token = torch.cat([feature_0, class_token], dim=2)
        x = feature_0_with_token.permute(0, 2, 1)
        
        
        x = self.sa_layer_feature0(x, idx_0)
        
        
        
        
        class_token_feature_after_feature0 = x[:,:,-1]

        class_token_feature_after_feature1=self.linear4(class_token_feature_after_feature0)
        
        new_xyz, new_feature = sample_and_group(npoint=256, nsample=32, xyz=new_xyz, points=feature) 
        
        feature_1 = self.gather_local_1(new_feature)
        idx_1 = new_feature[:, :, :, 0].argsort(dim=2)[:, :, :32]  # 假设从 new_feature 获取 idx
        B, C1, N1 = feature_1.size()
        
        feature_1_with_token = torch.cat([feature_1, class_token_feature_after_feature1.unsqueeze(2)], dim=2)

        
        x = feature_1_with_token.permute(0, 2, 1)
        x = self.sa_layer_feature1(x, idx_1)
        class_token_feature_final = x[:, :, -1]  # [B, 256]
        features = class_token_feature_final
        
        x = self.relu(self.bn6(self.linear1(class_token_feature_final)))
        x = self.dp1(x)
        x = self.relu(self.bn7(self.linear2(x)))
        x = self.dp2(x)
        x = self.linear3(x)

        if return_features:
            return x, features
        else:
            return x

import torch

# 模拟配置参数
class CFG:
    def __init__(self):
        self.num_class = 5  # 假设分类类别数为5
        self.input_dim = 3  # 假设输入点云维度为3（仅坐标信息，无额外特征）
        self.npoint_list = [256, 128]  # 多尺度采样点数列表示例
        self.nsample_list = [16, 16]  # 对应多尺度采样的邻域点数列表示例
def contrast_loss(z1, z2, temperature=0.07):
    # Compute cosine similarity
    z1 = z1 / z1.norm(dim=1, keepdim=True)
    z2 = z2 / z2.norm(dim=1, keepdim=True)
    similarity = torch.matmul(z1, z2.t()) / temperature
    batch_size = z1.size(0)
    labels = torch.arange(batch_size).to(z1.device)
    loss = nn.CrossEntropyLoss()(similarity, labels)
    return loss

def augment_point_cloud(point_cloud, rotation_range=360, scale_range=(0.9, 1.1), translation_range=0.2, noise_std=0.01):
    theta = torch.empty(1).uniform_(-rotation_range / 2, rotation_range / 2) * (torch.pi / 180)
    rotation_matrix = torch.Tensor([[torch.cos(theta), -torch.sin(theta), 0],
                                   [torch.sin(theta), torch.cos(theta), 0],
                                   [0, 0, 1]])
    rotated_pc = torch.mm(point_cloud, rotation_matrix)
    scale_factor = torch.empty(1).uniform_(scale_range[0], scale_range[1])
    scaled_pc = rotated_pc * scale_factor
    translation = torch.randn(3) * translation_range
    translated_pc = scaled_pc + translation
    noise = torch.randn_like(translated_pc) * noise_std
    return translated_pc + noise


# model = PointTransformerCls(CFG()).cuda()
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# criterion = nn.CrossEntropyLoss()

# for epoch in range(num_epochs):
#     model.train()
#     for batch in dataloader:  # Dataloader returns [aug1, aug2] for each point cloud
#         aug1, aug2, labels = batch
#         aug1, aug2 = aug1.cuda(), aug2.cuda()
#         labels = labels.cuda()

#         # Forward pass for both augmentations
#         z1 = model(aug1)  # Class token feature for aug1
#         z2 = model(aug2)  # Class token feature for aug2

#         # Classification loss
#         cls_loss1 = criterion(z1, labels)
#         cls_loss2 = criterion(z2, labels)
#         cls_loss = (cls_loss1 + cls_loss2) / 2

#         # Contrast loss
#         contrast_loss_val = contrast_loss(z1, z2)

#         # Total loss
#         total_loss = cls_loss + 0.1 * contrast_loss_val  # Weight contrast loss with lambda=0.1

#         optimizer.zero_grad()
#         total_loss.backward()
#         optimizer.step()


# cfg = CFG()

# # 模拟点云数据，形状为 [batch_size, num_points, input_dim]，这里batch_size=4，num_points=1000，input_dim=3
# batch_size = 4
# num_points = 1000
# input_dim = cfg.input_dim
# point_cloud = torch.rand(batch_size, num_points, input_dim)

# # 创建模型实例
# model = PointTransformerCls(cfg)

# # 将模型设置为评估模式（例如在测试时一些层的行为会有变化，如Dropout等）
# model.eval()

# # 前向传播，运行模型
# with torch.no_grad():
#     output = model(point_cloud)
#     print("输出结果的形状:", output.shape)

