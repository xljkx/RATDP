import numpy as np

class GeometricRuleRobust:
    """基于向量叉乘的鲁棒几何规则控制律 (完全保留您的定制逻辑)"""
    def __init__(self, K_gains, J_scales):
        self.K = np.diag(K_gains)
        self.J = np.diag(J_scales)

    def compute_error(self, keypoints):
        # 目标(绿框): 0,1,2,3 ; 当前(蓝框): 4,5,6,7
        p1_s, p2_s, p3_s, p4_s = keypoints[0], keypoints[1], keypoints[2], keypoints[3]
        p1_h, p2_h, p3_h, p4_h = keypoints[4], keypoints[5], keypoints[6], keypoints[7]

        top_mid_s = (p1_s + p2_s) / 2.0
        bot_mid_s = (p3_s + p4_s) / 2.0
        
        top_mid_h = (p1_h + p2_h) / 2.0
        bot_mid_h = (p3_h + p4_h) / 2.0

        # ==========================================
        # ① & ②：底边接触面对齐 (最稳定的部位，不受遮挡影响)
        # ==========================================
        delta_cx = top_mid_s[0] - bot_mid_h[0]  
        delta_cy = top_mid_s[1] - bot_mid_h[1]  

        # ==========================================
        # ③ Rx 误差：使用向量叉乘求相对夹角 (彻底解决正负号问题)
        # ==========================================
        # 构建从下往上的方向向量
        vec_s = top_mid_s - bot_mid_s  # 绿轴向量
        vec_h = top_mid_h - bot_mid_h  # 蓝孔向量
        
        len_s = np.linalg.norm(vec_s)
        len_h = np.linalg.norm(vec_h)
        
        # 2D 叉乘：A_x * B_y - A_y * B_x
        # 结果为正表示蓝框相对绿框向右转，为负表示向左转
        cross_prod = (vec_s[0] * vec_h[1]) - (vec_s[1] * vec_h[0])
        
        # 计算 sin(theta)，在小角度下 sin(theta) 近似等于 theta (弧度)
        e_Rx = cross_prod / (len_s * len_h + 1e-8)

        # 丢弃受遮挡影响的 Ry 计算，返回 3维 误差
        return np.array([delta_cx, delta_cy, e_Rx], dtype=np.float32)

    def compute_action(self, keypoints):
        error = self.compute_error(keypoints)
        action = (self.K @ self.J) @ error
        return error, action


def extract_yolo_points(results):
    """
    双类别 YOLO 关键点提取器 
    (已升级：返回 8x2的坐标矩阵 和 8维的置信度向量，完美适配 run_model.py 的解包需求)
    """
    if not results or len(results[0].boxes) < 2:
        return None, None
        
    boxes = results[0].boxes.cls.cpu().numpy()
    boxes_conf = results[0].boxes.conf.cpu().numpy()
    kpts = results[0].keypoints.data.cpu().numpy()
    
    peg_idx = np.where(boxes == 0)[0]
    hole_idx = np.where(boxes == 1)[0]
    
    if len(peg_idx) == 0 or len(hole_idx) == 0:
        return None, None
        
    # 取置信度最高的那个轴和孔，防止背景干扰
    best_peg_idx = peg_idx[np.argmax(boxes_conf[peg_idx])]
    best_hole_idx = hole_idx[np.argmax(boxes_conf[hole_idx])]

    # 提取坐标 [4, 2]
    peg_kpts_xy = kpts[best_peg_idx, :, :2]
    hole_kpts_xy = kpts[best_hole_idx, :, :2]
    
    # 提取关键点置信度 [4]
    peg_kpts_conf = kpts[best_peg_idx, :, 2]
    hole_kpts_conf = kpts[best_hole_idx, :, 2]
    
    # 垂直拼接坐标为 [8, 2]，水平拼接置信度为 [8]
    kpts_8x2 = np.vstack([peg_kpts_xy, hole_kpts_xy])
    confs_8 = np.concatenate([peg_kpts_conf, hole_kpts_conf])
    
    return kpts_8x2, confs_8