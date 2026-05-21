import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from collections import deque 

# 从您的训练脚本中导入网络结构
from train_ratdp import RATDP_Network, TruncatedDiffusion 

class RATDP_Deployer:
    """终极版扩散模型在线推理封装器 (包含时序记忆与MaxAbs零点对齐)"""
    def __init__(self, model_path, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)
        print("⏳ 正在加载终极版扩散模型与归一化参数...")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        self.model = RATDP_Network().to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval() 
        
        self.diffusion = TruncatedDiffusion(T_trunc=50) 
        
        # 🌟 加载 MaxAbs 极值参数
        self.a_max_abs = checkpoint['a_max_abs']
        self.p_max_abs = checkpoint['p_max_abs']
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.H_OBS = 2  
        self.obs_deque = deque(maxlen=self.H_OBS)
        
        print("✅ 终极大脑加载完毕！已开启严格方向约束与零点对齐。")

    # 🌟 极简归一化：严格保持零点和符号
    def _norm(self, val, v_max_abs):
        return val / v_max_abs

    def _unnorm(self, norm_val, v_max_abs):
        return norm_val * v_max_abs

    @torch.no_grad()
    def predict_action(self, img_bgr, kpts, conf, a_coarse, pose):
        """执行序列化 DDIM 推理，返回物理单位的精修动作"""
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H, W, _ = img_rgb.shape
        
        img_global_tensor = self.transform(cv2.resize(img_rgb, (224, 224))) 
        
        patches_list = []
        for (x, y) in kpts:
            x, y = int(x), int(y)
            x1, y1 = max(x-32, 0), max(y-32, 0)
            x2, y2 = min(x+32, W), min(y+32, H)
            patch = np.zeros((64, 64, 3), dtype=np.uint8)
            ph = y2 - y1; pw = x2 - x1
            if ph > 0 and pw > 0:
                patch[0:ph, 0:pw] = img_rgb[y1:y2, x1:x2]
            patches_list.append(self.transform(patch))
        patches_tensor = torch.stack(patches_list) 

        norm_kpts = kpts.copy()
        norm_kpts[:, 0] = 2.0 * norm_kpts[:, 0] / W - 1.0
        norm_kpts[:, 1] = 2.0 * norm_kpts[:, 1] / H - 1.0
        kpts_tensor = torch.tensor(norm_kpts).float() 
        
        conf_tensor = torch.tensor(conf).float() 
        
        # 🌟 使用 MaxAbs 归一化传入动作和位姿
        coarse_tensor = torch.tensor(self._norm(a_coarse, self.a_max_abs)).float() 
        pose_tensor = torch.tensor(self._norm(pose, self.p_max_abs)).float() 

        current_obs = {
            'img_global': img_global_tensor, 'patches': patches_tensor,
            'kpts': kpts_tensor, 'conf': conf_tensor,
            'coarse_a': coarse_tensor, 'pose': pose_tensor
        }
        
        if len(self.obs_deque) == 0:
            for _ in range(self.H_OBS):
                self.obs_deque.append(current_obs)
        else:
            self.obs_deque.append(current_obs) 

        batch = {}
        for key in current_obs.keys():
            batch[key] = torch.stack([obs[key] for obs in self.obs_deque]).unsqueeze(0).to(self.device)

        current_coarse_batch = coarse_tensor.unsqueeze(0).to(self.device)
        condition = self.model.get_condition(batch)

        K_steps = 3
        timesteps = torch.linspace(self.diffusion.T_trunc - 1, 0, K_steps).long().to(self.device)
        
        sigma_init = 0.2
        x_t = sigma_init * torch.randn_like(current_coarse_batch)

        for i in range(len(timesteps)):
            t = timesteps[i].unsqueeze(0)
            
            a_t_anchored = current_coarse_batch + x_t 
            eps_hat = self.model.denoise_net(a_t_anchored, t.float(), condition)
            
            alpha_bar_t = self.diffusion.alphas_bar[t]
            x_0_pred = (x_t - torch.sqrt(1 - alpha_bar_t) * eps_hat) / torch.sqrt(alpha_bar_t)
            
            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1].unsqueeze(0)
                alpha_bar_next = self.diffusion.alphas_bar[t_next]
                x_t = torch.sqrt(alpha_bar_next) * x_0_pred + torch.sqrt(1 - alpha_bar_next) * eps_hat
            else:
                x_t = x_0_pred
                
        a_refined_norm = current_coarse_batch + x_t 
        a_refined_np = a_refined_norm.squeeze(0).cpu().numpy()
        
        # 🌟 使用 MaxAbs 进行反归一化输出
        a_refined_phys = self._unnorm(a_refined_np, self.a_max_abs)
        
        return a_refined_phys