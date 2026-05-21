import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
import math
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter 
import time 

# ================= 配置区域 =================
DATA_DIR = r"D:\Yolopose+\ratdp_project\dataset_cleaned"  
MODEL_SAVE_DIR = r"D:\Yolopose+\ratdp_project\models_real2"

T_TRUNC = 50           
ACTION_DIM = 6         
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 150

H_OBS = 2 
UNFREEZE_EPOCH = 80

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ==========================================

# ---------------------------------------------------------
# 1. 核心网络组件
# ---------------------------------------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)

class GlobalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.encoder = nn.Sequential(*list(resnet.children())[:7])
        self.pool = nn.AdaptiveAvgPool2d(1)
        
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.pool(self.encoder(x)).squeeze(-1).squeeze(-1) 

class LocalROIEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(256, 64)

    def forward(self, patches):
        B, N, C, H, W = patches.shape
        x = patches.view(B * N, C, H, W)
        x = self.cnn(x).squeeze(-1).squeeze(-1) 
        x = self.fc(x)                          
        return x.view(B, N, 64)  

class CrossAttentionFusion(nn.Module):
    def __init__(self, global_dim=256, local_dim=64, geo_dim=128, embed_dim=256):
        super().__init__()
        self.q_proj = nn.Linear(global_dim, embed_dim)
        self.k_local_proj = nn.Linear(local_dim, embed_dim)
        self.k_geo_proj = nn.Linear(geo_dim, embed_dim)
        
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU())

    def forward(self, f_global, f_local_seq, f_geo):
        Q = self.q_proj(f_global).unsqueeze(1)
        KV = torch.cat([self.k_local_proj(f_local_seq), self.k_geo_proj(f_geo).unsqueeze(1)], dim=1)
        
        attn_out, _ = self.attn(Q, KV, KV)
        out = self.norm(Q + attn_out).squeeze(1) 
        return self.ff(out)

class FiLMLayer(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.proj = nn.Linear(cond_dim, feat_dim * 2)
    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return x * (1 + gamma) + beta

class UpgradedDenoisingMLP(nn.Module):
    def __init__(self, action_dim=6, cond_dim=256, time_emb_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(time_emb_dim), nn.Linear(time_emb_dim, time_emb_dim), nn.Mish())
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim + time_emb_dim, 256), nn.Mish())

        self.fc1 = nn.Linear(action_dim, 256)
        self.film1 = FiLMLayer(256, 256)
        
        self.fc2 = nn.Linear(256, 256)
        self.film2 = FiLMLayer(256, 256)
        
        self.fc_out = nn.Linear(256, action_dim)

    def forward(self, a_t, t, condition):
        total_cond = self.cond_mlp(torch.cat([condition, self.time_mlp(t)], dim=-1))
        
        x = F.mish(self.fc1(a_t))
        x = F.mish(self.film1(x, total_cond))  
        x = F.mish(self.fc2(x))
        x = F.mish(self.film2(x, total_cond))
        return self.fc_out(x)

class RATDP_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_enc = GlobalEncoder()
        self.local_enc = LocalROIEncoder()
        
        # 🌟 核心升维：kpts(16) + conf(8) + coarse_a(6) + pose(6) + force(6) = 42维
        self.geo_enc = nn.Sequential(nn.Linear(42, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 128))
        
        self.cross_attn_fusion = CrossAttentionFusion()
        self.temporal_mlp = nn.Sequential(
            nn.Linear(H_OBS * 256, 256),
            nn.LayerNorm(256),
            nn.Mish()
        )
        self.denoise_net = UpgradedDenoisingMLP(action_dim=ACTION_DIM, cond_dim=256)

    def get_condition(self, batch):
        B, H_seq = batch['img_global'].shape[0], batch['img_global'].shape[1]
        
        img_global = batch['img_global'].view(B * H_seq, 3, 224, 224)
        patches = batch['patches'].view(B * H_seq, 8, 3, 64, 64)
        kpts = batch['kpts'].view(B * H_seq, 16)
        conf = batch['conf'].view(B * H_seq, 8)
        a_coarse = batch['coarse_a'].view(B * H_seq, 6)
        pose = batch['pose'].view(B * H_seq, 6)
        
        # 🌟 提取新增的力觉特征
        force = batch['force'].view(B * H_seq, 6) 

        f_global = self.global_enc(img_global)
        f_local_seq = self.local_enc(patches)
        
        # 🌟 将 force 拼接到最后，整体维度达到 42，送入几何编码器
        f_geo = self.geo_enc(torch.cat([kpts, conf, a_coarse, pose, force], dim=-1))
        
        f_fused = self.cross_attn_fusion(f_global, f_local_seq, f_geo)
        f_temporal = f_fused.view(B, H_seq * 256)
        return self.temporal_mlp(f_temporal)

# ---------------------------------------------------------
# 2. 截断扩散策略核心调度器 (包含全新径向顺从惩罚)
# ---------------------------------------------------------
class TruncatedDiffusion:
    def __init__(self, T_trunc=50):
        self.T_trunc = T_trunc
        steps = T_trunc + 1
        s = 0.008
        t = torch.linspace(0, T_trunc, steps, dtype=torch.float64) / T_trunc
        alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        self.register_buffer('alphas_bar', torch.cumprod(1.0 - torch.clip(betas, 0.0001, 0.999), dim=0).float())

    def register_buffer(self, name, val): setattr(self, name, val.to(DEVICE))

    def compute_loss(self, model, batch):
        a_gt = batch['expert_a'].to(DEVICE)
        a_coarse = batch['coarse_a_current'].to(DEVICE) 
        B = a_gt.shape[0]

        condition = model.get_condition(batch)
        t = torch.randint(0, self.T_trunc, (B,), device=DEVICE).long()
        
        alpha_bar_t = self.alphas_bar[t].view(-1, 1)
        epsilon = torch.randn_like(a_gt)
        a_t_anchored = a_coarse + torch.sqrt(alpha_bar_t) * (a_gt - a_coarse) + torch.sqrt(1 - alpha_bar_t) * epsilon
        
        epsilon_hat = model.denoise_net(a_t_anchored, t.float(), condition)
        loss_noise = F.mse_loss(epsilon_hat, epsilon)

        # ====================================================
        # 🔴 自定义物理惩罚 Loss 组合拳 (根治南辕北辙 + 下插锁定)
        # ====================================================
        a_0_pred = a_coarse + (a_t_anchored - torch.sqrt(1 - alpha_bar_t) * epsilon_hat) / torch.sqrt(alpha_bar_t)
        
        pred_vx = a_0_pred[:, 0]
        pred_vy = a_0_pred[:, 1]
        pred_vz = a_0_pred[:, 2]
        coarse_vx = a_coarse[:, 0]
        coarse_vy = a_coarse[:, 1]
        
        # 计算基础惩罚值
        xy_misalignment = torch.sqrt(coarse_vx**2 + coarse_vy**2)
        penalty_z_drop = xy_misalignment * torch.abs(pred_vz)
        pred_vxy_magnitude = torch.sqrt(pred_vx**2 + pred_vy**2)
        penalty_xy_lock = torch.abs(pred_vz) * pred_vxy_magnitude
        
        penalty_x = F.relu(-pred_vx * coarse_vx)
        penalty_y = F.relu(-pred_vy * coarse_vy)

        # --------------------------------------------------
        # 🌟 修复 2：SNR 动态加权 (防止大 t 阶段的梯度爆炸)
        # alpha_bar_t 越小(噪声越多)，乘上去的权重就越小，压制数学误差
        # --------------------------------------------------
        weight_t = alpha_bar_t.view(-1)
        
        loss_penalty_z = torch.mean((penalty_z_drop + 3.0 * penalty_xy_lock) * weight_t)
        loss_penalty_dir = torch.mean((penalty_x + penalty_y) * weight_t)

        # 综合 Loss
        total_loss = loss_noise + 3.0 * loss_penalty_z + 5.0 * loss_penalty_dir
        
        # --------------------------------------------------
        # 🌟 修复 3：真实动作误差监控 (只统计即将看清的阶段)
        # --------------------------------------------------
        with torch.no_grad():
            # 我们只关心 t < 15 (低噪声阶段) 的动作预测误差
            # 因为这才是真正决定机械臂部署时表现的阶段
            low_noise_mask = (t < 15)
            if low_noise_mask.sum() > 0:
                action_mse = F.mse_loss(a_0_pred[low_noise_mask], a_gt[low_noise_mask])
            else:
                # 如果这个 batch 凑巧全是高噪声，就用噪声误差替代，防止报错
                action_mse = loss_noise 
            
        return {
            'total': total_loss,
            'noise': loss_noise,
            'penalty_z': loss_penalty_z,
            'penalty_dir': loss_penalty_dir,
            'action_mse': action_mse
        }

# ---------------------------------------------------------
# 3. 多模态历史序列数据集 (采用 MaxAbs 严格零点归一化)
# ---------------------------------------------------------
class MultiModalDataset(Dataset):
    def __init__(self, data_dir):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        all_experts, all_coarses, all_poses, all_forces = [], [], [], []
        
        episodes = sorted([d for d in os.listdir(data_dir) if d.startswith("episode_")])
        for ep in episodes:
            ep_path = os.path.join(data_dir, ep)
            data_file = os.path.join(ep_path, "data.npz")
            if not os.path.exists(data_file): continue
            
            data = np.load(data_file)
            for i in range(len(data['expert_actions'])):
                force_data = data['force'][i] if 'force' in data else np.zeros(6, dtype=np.float32)
                self.samples.append({
                    'ep_path': ep_path, 
                    'img_path': os.path.join(ep_path, "images", f"{i:04d}.jpg"),
                    'kpts': data['keypoints'][i],
                    'coarse_a': data['coarse_actions'][i],
                    'expert_a': data['expert_actions'][i],
                    'pose': data['tcp_poses'][i],
                    'force': force_data  # 🌟 读入力觉
                })
                all_experts.append(data['expert_actions'][i])
                all_coarses.append(data['coarse_actions'][i])
                all_poses.append(data['tcp_poses'][i])
                all_forces.append(force_data)
        
        # 🌟 分别计算三大物理量的 MaxAbs，保证 0 点不漂移
        self.a_max_abs = np.clip(np.max(np.abs(all_experts), axis=0), 0.01, None)
        self.p_max_abs = np.clip(np.max(np.abs(all_poses), axis=0), 0.01, None)
        self.f_max_abs = np.clip(np.max(np.abs(all_forces), axis=0), 0.01, None)
        
        print(f"✅ 数据加载完成，共 {len(self.samples)} 帧 (已启动多模态力觉融合)。")

    def __len__(self): return len(self.samples)
    
    def _norm(self, val, v_max_abs): 
        return val / v_max_abs 

    def __getitem__(self, idx):
        curr_ep = self.samples[idx]['ep_path']
        seq_samples = []
        for step in range(H_OBS - 1, -1, -1):
            hist_idx = idx - step
            if hist_idx < 0 or self.samples[hist_idx]['ep_path'] != curr_ep:
                hist_idx = idx 
            seq_samples.append(self.samples[hist_idx])

        # 🌟 字典中新增 force 队列
        batch_seq = {'img_global': [], 'patches': [], 'kpts': [], 'conf': [], 'coarse_a': [], 'pose': [], 'force': []}
        
        for s in seq_samples:
            img = cv2.cvtColor(cv2.imread(s['img_path']), cv2.COLOR_BGR2RGB)
            H, W, _ = img.shape
            
            batch_seq['img_global'].append(self.transform(cv2.resize(img, (224, 224))))
            
            patches = []
            for (x, y) in s['kpts']:
                x1, y1 = max(int(x)-32, 0), max(int(y)-32, 0)
                patch = np.zeros((64, 64, 3), dtype=np.uint8)
                ph, pw = min(int(y)+32, H) - y1, min(int(x)+32, W) - x1
                if ph > 0 and pw > 0: patch[0:ph, 0:pw] = img[y1:y1+ph, x1:x1+pw]
                patches.append(self.transform(patch))
            batch_seq['patches'].append(torch.stack(patches))
            
            norm_kpts = s['kpts'].copy()
            norm_kpts[:, 0] = 2.0 * norm_kpts[:, 0] / W - 1.0
            norm_kpts[:, 1] = 2.0 * norm_kpts[:, 1] / H - 1.0
            batch_seq['kpts'].append(torch.tensor(norm_kpts).float())
            batch_seq['conf'].append(torch.ones((8,), dtype=torch.float32))
            batch_seq['coarse_a'].append(torch.tensor(self._norm(s['coarse_a'], self.a_max_abs)).float())
            batch_seq['pose'].append(torch.tensor(self._norm(s['pose'], self.p_max_abs)).float())
            
            # ====================================================
            # 🌟 核心：力觉归一化与 XY 特征提权
            # ====================================================
            norm_force = self._norm(s['force'], self.f_max_abs).copy()
            # 给 Fx 和 Fy 施加 2.0 倍的网络激活增益，强迫网络对微小的径向摩擦力极其敏感
            norm_force[0] *= 2.0
            norm_force[1] *= 2.0
            batch_seq['force'].append(torch.tensor(norm_force).float())

        out = {k: torch.stack(v) for k, v in batch_seq.items()}
        curr_s = self.samples[idx]
        out['expert_a'] = torch.tensor(self._norm(curr_s['expert_a'], self.a_max_abs)).float()
        out['coarse_a_current'] = torch.tensor(self._norm(curr_s['coarse_a'], self.a_max_abs)).float()
        
        return out

# ---------------------------------------------------------
# 4. 主训练循环 (携带丰富终端监控)
# ---------------------------------------------------------
def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(MODEL_SAVE_DIR, "logs"))

    dataset = MultiModalDataset(DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)
    
    model = RATDP_Network().to(DEVICE)
    diffusion = TruncatedDiffusion(T_trunc=T_TRUNC)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UNFREEZE_EPOCH) 

    print(f"\n🚀 开始终极版 RATDP 训练！(包含方向惩罚、径向顺从锁定与MaxAbs归一化)")
    
    best_act_mse = float('inf')
    global_step = 0 
    
    for epoch in range(1, EPOCHS + 1):
        if epoch == UNFREEZE_EPOCH:
            print(f"\n🔥 Epoch {epoch}: 开启终极视觉微调！解冻 ResNet 骨干网络...")
            for param in model.global_enc.encoder.parameters():
                param.requires_grad = True
                
            optimizer = torch.optim.AdamW([
                {'params': model.global_enc.encoder.parameters(), 'lr': LR * 0.1}, 
                {'params': model.local_enc.parameters(), 'lr': LR},
                {'params': model.cross_attn_fusion.parameters(), 'lr': LR},
                {'params': model.temporal_mlp.parameters(), 'lr': LR},
                {'params': model.geo_enc.parameters(), 'lr': LR},
                {'params': model.denoise_net.parameters(), 'lr': LR}
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - UNFREEZE_EPOCH + 1)
            print("✅ 差分学习率优化器已就绪！")

        model.train()
        epoch_loss, epoch_noise, epoch_pen_z, epoch_pen_dir, epoch_act_mse = 0.0, 0.0, 0.0, 0.0, 0.0
        start_time = time.time()
        
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{EPOCHS}]", leave=False)
        for batch in pbar:
            for k, v in batch.items(): batch[k] = v.to(DEVICE)
                
            optimizer.zero_grad()
            loss_dict = diffusion.compute_loss(model, batch)
            loss = loss_dict['total']
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_noise += loss_dict['noise'].item()
            epoch_pen_z += loss_dict['penalty_z'].item()
            epoch_pen_dir += loss_dict['penalty_dir'].item()
            epoch_act_mse += loss_dict['action_mse'].item()
            global_step += 1
            
            pbar.set_postfix({
                'T_Loss': f"{loss.item():.3f}", 
                'N_Loss': f"{loss_dict['noise'].item():.3f}",
                'Act_MSE': f"{loss_dict['action_mse'].item():.3f}"
            })
            
        scheduler.step()
        
        batches = len(dataloader)
        avg_loss = epoch_loss / batches
        avg_noise = epoch_noise / batches
        avg_pen_z = epoch_pen_z / batches
        avg_pen_dir = epoch_pen_dir / batches
        avg_act_mse = epoch_act_mse / batches
        
        writer.add_scalar('Loss/Total', avg_loss, epoch)
        writer.add_scalar('Loss/Noise', avg_noise, epoch)
        writer.add_scalar('Loss/Penalty_Z', avg_pen_z, epoch)
        writer.add_scalar('Loss/Penalty_Dir', avg_pen_dir, epoch)
        writer.add_scalar('Metrics/Action_MSE', avg_act_mse, epoch)
        
        epoch_time = time.time() - start_time
        eta_seconds = epoch_time * (EPOCHS - epoch)
        eta_str = f"{int(eta_seconds // 3600)}h {int((eta_seconds % 3600) // 60)}m"
        
        print(f"Ep [{epoch:03d}/{EPOCHS}] ⏱️ ETA: {eta_str} | "
              f"📉 Total: {avg_loss:.4f} (Noise: {avg_noise:.4f}, PenZ: {avg_pen_z:.4f}, PenDir: {avg_pen_dir:.4f}) | "
              f"🎯 Act_MSE: {avg_act_mse:.4f} | LR: {scheduler.get_last_lr()[0]:.1e}")
        
        # 🌟 以物理动作误差作为评判标准保存模型，并保存 MaxAbs 极值
        if avg_act_mse < best_act_mse:
            best_act_mse = avg_act_mse
            torch.save({
                'model_state_dict': model.state_dict(),
                'a_max_abs': dataset.a_max_abs, 
                'p_max_abs': dataset.p_max_abs,
                'f_max_abs': dataset.f_max_abs
            }, os.path.join(MODEL_SAVE_DIR, "ratdp_best.pth"))
            print(f"  👉 [New Best Model!] Act_MSE 降至 {best_act_mse:.5f}，已保存。")

    writer.close()

if __name__ == "__main__":
    main()