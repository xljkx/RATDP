import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class ActionNormalizer:
    """管理动作的归一化和反归一化"""
    def __init__(self, all_actions):
        # 统计整个数据集中各维度的极值
        self.min_val = np.min(all_actions, axis=0)
        self.max_val = np.max(all_actions, axis=0)
        # 防止最大最小值一样导致除零错
        self.max_val = np.where(self.max_val == self.min_val, self.max_val + 1e-6, self.max_val)

    def normalize(self, action):
        # 映射到 [-1, 1]
        return 2.0 * (action - self.min_val) / (self.max_val - self.min_val) - 1.0

    def unnormalize(self, norm_action):
        # 从 [-1, 1] 还原为物理单位
        return (norm_action + 1.0) / 2.0 * (self.max_val - self.min_val) + self.min_val

class RATDPDataset(Dataset):
    def __init__(self, data_dir, image_size=(224, 224)):
        self.data_dir = data_dir
        self.image_size = image_size
        self.samples = []
        
        # 图像转换为 PyTorch Tensor 的操作
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # ImageNet 标准
        ])

        print(f"🔍 正在扫描数据集: {data_dir} ...")
        self._load_all_data()

    def _load_all_data(self):
        all_expert_actions = []
        
        # 遍历所有 episode 文件夹
        episodes = sorted([d for d in os.listdir(self.data_dir) if d.startswith("episode_")])
        for ep in episodes:
            ep_path = os.path.join(self.data_dir, ep)
            data_file = os.path.join(ep_path, "data.npz")
            img_dir = os.path.join(ep_path, "images")
            
            if not os.path.exists(data_file):
                continue
                
            # 读取 .npz 文件
            data = np.load(data_file)
            expert_actions = data['expert_actions'] # [N, 6]
            coarse_actions = data['coarse_actions'] # [N, 6]
            keypoints = data['keypoints']           # [N, 8, 2]
            
            all_expert_actions.append(expert_actions)
            
            # 组装样本路径
            num_frames = len(expert_actions)
            for i in range(num_frames):
                img_path = os.path.join(img_dir, f"{i:04d}.jpg")
                self.samples.append({
                    'img_path': img_path,
                    'expert_a': expert_actions[i],
                    'coarse_a': coarse_actions[i],
                    'kpts': keypoints[i]
                })

        # 初始化动作归一化器
        all_actions_concat = np.concatenate(all_expert_actions, axis=0)
        self.action_normalizer = ActionNormalizer(all_actions_concat)
        print(f"✅ 数据加载完成！共获取 {len(self.samples)} 帧样本。")

    def _crop_and_transform(self, image, kpts):
        """执行 ROI 裁剪并转换关键点坐标"""
        H, W, _ = image.shape
        # 找到关键点的边界框
        min_x, min_y = np.min(kpts, axis=0)
        max_x, max_y = np.max(kpts, axis=0)
        
        # 向外扩展 50 像素 (Padding)
        pad = 50
        x1 = max(int(min_x - pad), 0)
        y1 = max(int(min_y - pad), 0)
        x2 = min(int(max_x + pad), W)
        y2 = min(int(max_y + pad), H)
        
        # 如果裁剪区域太小（比如目标丢失），给个默认中心裁剪
        if x2 <= x1 or y2 <= y1:
            cx, cy = W//2, H//2
            x1, y1, x2, y2 = cx-112, cy-112, cx+112, cy+112
        
        # 1. 裁剪图像
        cropped_img = image[y1:y2, x1:x2]
        crop_h, crop_w = cropped_img.shape[:2]
        
        # Resize 到统一尺寸 224x224
        resized_img = cv2.resize(cropped_img, self.image_size)
        
        # 2. 变换并归一化关键点
        # 减去裁剪偏移量
        kpts_new = kpts.copy()
        kpts_new[:, 0] -= x1
        kpts_new[:, 1] -= y1
        
        # 归一化到 [-1, 1] 区间 (对应 Resize 后的图像)
        kpts_new[:, 0] = 2.0 * (kpts_new[:, 0] / crop_w) - 1.0
        kpts_new[:, 1] = 2.0 * (kpts_new[:, 1] / crop_h) - 1.0
        
        return resized_img, kpts_new

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 1. 读取并裁剪图像
        img_bgr = cv2.imread(sample['img_path'])
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        cropped_img, norm_kpts = self._crop_and_transform(img_rgb, sample['kpts'])
        img_tensor = self.transform(cropped_img) # 转换为 Tensor [3, 224, 224]
        
        # 2. 归一化动作
        norm_expert_a = self.action_normalizer.normalize(sample['expert_a'])
        norm_coarse_a = self.action_normalizer.normalize(sample['coarse_a'])
        
        # 返回装配好的状态字典
        return {
            'image': img_tensor,                                # [3, 224, 224]
            'keypoints': torch.tensor(norm_kpts).float(),       # [8, 2]
            'coarse_action': torch.tensor(norm_coarse_a).float(), # [6]
            'expert_action': torch.tensor(norm_expert_a).float()  # [6]
        }

# 测试代码是否工作正常
if __name__ == "__main__":
    DATA_DIR = r"D:\Yolopose+\ratdp_project\dataset" # 替换为您的实际路径
    
    # 只要您的硬盘里有一条采集好的 episode_0000 数据，就可以运行测试
    dataset = RATDPDataset(DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    for batch in dataloader:
        print("图像 Tensor Shape:", batch['image'].shape)
        print("归一化粗动作 (a_coarse):", batch['coarse_action'][0])
        print("归一化专家动作 (a_expert):", batch['expert_action'][0])
        break
    print("🎉 Dataset 模块运转完美，随时可以开始喂给扩散模型！")