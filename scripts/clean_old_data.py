import os
import numpy as np
import glob

def process_old_dataset(data_dir, vz_threshold=0.05):
    print(f"🔍 正在扫描数据集目录: {data_dir}")
    
    if not os.path.exists(data_dir):
        print("❌ 找不到数据集目录，请检查路径！")
        return

    episodes = sorted([d for d in os.listdir(data_dir) if d.startswith("episode_")])
    processed_count = 0
    skipped_count = 0

    for ep in episodes:
        ep_path = os.path.join(data_dir, ep)
        data_file = os.path.join(ep_path, "data.npz")
        img_dir = os.path.join(ep_path, "images")

        if not os.path.exists(data_file):
            continue

        # 1. 加载数据字典
        data = np.load(data_file)
        
        # 2. 判断是否为新数据 (如果已经有 force 且里面有非零数值，说明是新采集的力觉数据，跳过)
        if 'force' in data.files:
            # 简单校验一下是不是我们之前补的纯0数据
            if np.any(data['force'] != 0):
                print(f"⏭️ 跳过 {ep}: 检测到真实的力觉新数据。")
                skipped_count += 1
                continue

        expert_actions = data['expert_actions']
        
        # 3. 寻找下插发生的第一帧 (断尾点)
        vz_array = expert_actions[:, 2] # 提取所有帧的 Z 轴速度
        
        # 找到绝对值大于阈值的索引
        drop_indices = np.where(np.abs(vz_array) > vz_threshold)[0]
        
        if len(drop_indices) > 0:
            trunc_idx = drop_indices[0] # 切割点就是第一次超速的地方
            action_status = f"✂️ 发现 Z 轴下落，将帧数从 {len(expert_actions)} 截断至 -> {trunc_idx}"
        else:
            trunc_idx = len(expert_actions)
            action_status = f"✅ 未发现下落动作，保留全部 {trunc_idx} 帧"

        # 如果这一条数据第一帧就在往下插，直接警告
        if trunc_idx == 0:
            print(f"⚠️ 警告 {ep}: 第一帧就在下插，该片段已无可用水平找正数据！建议手动删除该文件夹。")
            continue

        # 4. 截断所有数据数组
        new_expert = expert_actions[:trunc_idx]
        new_coarse = data['coarse_actions'][:trunc_idx]
        new_kpts = data['keypoints'][:trunc_idx]
        new_poses = data['tcp_poses'][:trunc_idx]

        # 5. 生成 0 占位的力觉数据
        new_force = np.zeros((trunc_idx, 6), dtype=np.float32)

        # 6. 覆盖保存回 data.npz
        np.savez(data_file,
                 expert_actions=new_expert,
                 coarse_actions=new_coarse,
                 keypoints=new_kpts,
                 tcp_poses=new_poses,
                 force=new_force)

        # 7. 同步清理多余的图片 (瘦身，防止 DataLoader 读图时报错)
        if os.path.exists(img_dir):
            all_imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
            deleted_imgs = 0
            for img_path in all_imgs:
                # 提取文件名中的数字，例如 "0045.jpg" -> 45
                basename = os.path.basename(img_path)
                img_idx = int(os.path.splitext(basename)[0])
                
                # 如果图片的索引超过了截断点，说明是下落阶段的废图，直接删除
                if img_idx >= trunc_idx:
                    os.remove(img_path)
                    deleted_imgs += 1
            
            if deleted_imgs > 0:
                action_status += f" (已删除 {deleted_imgs} 张废弃图片 🗑️)"

        print(f"处理 {ep}: {action_status}")
        processed_count += 1

    print("\n🎉 老数据清洗与格式转换彻底完成！")
    print(f"📊 统计: 共处理 {processed_count} 个老片段，跳过 {skipped_count} 个新片段。")
    print("👉 您现在可以直接运行最新的 train_ratdp.py 去训练了！")

if __name__ == "__main__":
    # 请确认这个路径是您存放数据集的准确位置！
    DATASET_DIRECTORY = r"D:\Yolopose+\ratdp_project\dataset_cleaned"
    
    # 执行清洗
    process_old_dataset(DATASET_DIRECTORY, vz_threshold=0.002)