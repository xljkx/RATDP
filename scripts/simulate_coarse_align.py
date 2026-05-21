import cv2
import numpy as np
import pyzed.sl as sl
from ultralytics import YOLO

# ================= 配置区域 =================
# 1. 模型路径
MODEL_PATH = r"D:\Yolopose+\ratdp_project\Training_Results\ratdp_dual_class_parallel_loss3\weights\best.pt"

# 2. 参数设置
CONF_THRESHOLD = 0.5
K_GAINS = [0.3, 0.3, 0.2, 0.15, 0.2]
J_SCALES = [0.001, 0.001, 1.0, 1.0, 0.001]
# ==========================================

class GeometricRule:
    """修正后的 2D 几何规则：孔(蓝) 移动向 轴(绿)"""
    def __init__(self, K_gains, J_scales):
        self.K = np.diag(K_gains)
        self.J = np.diag(J_scales)

    def compute_error(self, keypoints):
        """输入 [8, 2] 关键点，输出 [5] 的误差向量"""
        # 目标 (Fixed): 轴 Shaft
        p1_s, p2_s, p3_s, p4_s = keypoints[0], keypoints[1], keypoints[2], keypoints[3]
        # 当前 (Moving): 孔 Hole
        p1_h, p2_h, p3_h, p4_h = keypoints[4], keypoints[5], keypoints[6], keypoints[7]

        # ① X, Y 平移误差 = 目标(轴) - 当前(孔)
        cx_s = np.mean([p1_s[0], p2_s[0], p3_s[0], p4_s[0]])
        cy_s = np.mean([p1_s[1], p2_s[1], p3_s[1], p4_s[1]])
        cx_h = np.mean([p1_h[0], p2_h[0], p3_h[0], p4_h[0]])
        cy_h = np.mean([p1_h[1], p2_h[1], p3_h[1], p4_h[1]])
        delta_cx = cx_s - cx_h  # <--- 修正点
        delta_cy = cy_s - cy_h  # <--- 修正点

        # ② 绕 Z 轴旋转误差 Rz = 目标(轴) - 当前(孔)
        vec_s = ((p1_s + p2_s)/2.0) - ((p3_s + p4_s)/2.0)
        vec_h = ((p1_h + p2_h)/2.0) - ((p3_h + p4_h)/2.0)
        theta_s = np.arctan2(vec_s[1], vec_s[0])
        theta_h = np.arctan2(vec_h[1], vec_h[0])
        e_Rz = theta_s - theta_h  # <--- 修正点
        e_Rz = (e_Rz + np.pi) % (2 * np.pi) - np.pi

        # ③ 倾斜误差 Rx (梯形度差) = 目标(轴) - 当前(孔)
        l_top_s, l_bot_s = np.linalg.norm(p2_s - p1_s), np.linalg.norm(p3_s - p4_s)
        trap_s = (l_bot_s - l_top_s) / (l_bot_s + l_top_s + 1e-8)
        
        l_top_h, l_bot_h = np.linalg.norm(p2_h - p1_h), np.linalg.norm(p3_h - p4_h)
        trap_h = (l_bot_h - l_top_h) / (l_bot_h + l_top_h + 1e-8)
        e_Rx = trap_s - trap_h    # <--- 修正点

        # ④ 深度误差 Z (面积缩放比)
        A_s = self._shoelace_area(p1_s, p2_s, p3_s, p4_s)
        A_h = self._shoelace_area(p1_h, p2_h, p3_h, p4_h)
        # 如果孔(A_h)显得比轴大，说明孔离相机太近，A_s/A_h < 1，生成负速度使其远离
        e_z = np.sqrt(A_s / (A_h + 1e-8)) - 1.0 

        return np.array([delta_cx, delta_cy, e_Rz, e_Rx, e_z], dtype=np.float32)

    def compute_coarse_action(self, keypoints):
        error = self.compute_error(keypoints)
        action = (self.K @ self.J) @ error
        return error, action

    @staticmethod
    def _shoelace_area(p1, p2, p3, p4):
        pts = np.array([p1, p2, p3, p4])
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def extract_yolo_points(results):
    if not results or len(results[0].boxes) < 2:
        return None
        
    boxes = results[0].boxes.cls.cpu().numpy()
    kpts = results[0].keypoints.data.cpu().numpy()
    
    peg_idx = np.where(boxes == 0)[0]
    hole_idx = np.where(boxes == 1)[0]
    
    if len(peg_idx) == 0 or len(hole_idx) == 0:
        return None
        
    best_peg = kpts[peg_idx[0], :, :2]
    best_hole = kpts[hole_idx[0], :, :2]
    
    return np.vstack([best_peg, best_hole])

def simulate_movement_2d(moving_pts, error_5d):
    """仿真移动主体 (孔)"""
    delta_cx, delta_cy, e_Rz, _, _ = error_5d
    
    # 1. 补偿平移 (当前位置 + 补偿误差 = 目标位置)
    pts_moved = moving_pts + np.array([delta_cx, delta_cy])
    
    # 2. 补偿旋转
    centroid = np.mean(pts_moved, axis=0)
    angle = e_Rz 
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    
    pts_simulated = []
    for pt in pts_moved:
        pt_centered = pt - centroid
        pt_rotated = R @ pt_centered
        pts_simulated.append(pt_rotated + centroid)
        
    return np.array(pts_simulated, dtype=np.int32)

def draw_overlay(frame, pts, color, thickness=2, fill=False, alpha=0.4):
    pts_int = pts.astype(np.int32).reshape((-1, 1, 2))
    if fill:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts_int], color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, [pts_int], isClosed=True, color=color, thickness=thickness)
    for p in pts_int:
        cv2.circle(frame, tuple(p[0]), 4, color, -1)

def main():
    print(f"🔄 正在加载 YOLO 模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    rule = GeometricRule(K_gains=K_GAINS, J_scales=J_SCALES)

    print("📷 正在初始化 ZED 相机...")
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = 30
    
    err = zed.open(init_params)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"❌ 无法打开 ZED 相机, 错误码: {err}")
        return

    image_zed = sl.Mat()
    runtime_parameters = sl.RuntimeParameters()

    print("✅ ZED 实时仿真已启动！")

    while True:
        if zed.grab(runtime_parameters) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            frame_bgra = image_zed.get_data()
            frame = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)

            results = model(frame, conf=CONF_THRESHOLD, verbose=False)
            kpts_8x2 = extract_yolo_points(results)
            
            if kpts_8x2 is not None:
                shaft_pts = kpts_8x2[:4] # 目标(绿)
                hole_pts = kpts_8x2[4:]  # 移动体(蓝)
                
                # 计算误差
                error, action = rule.compute_coarse_action(kpts_8x2)
                
                # 仿真：移动孔
                hole_simulated = simulate_movement_2d(hole_pts, error)

                # ================= 绘图可视化 =================
                # 画目标：轴 (绿色)
                draw_overlay(frame, shaft_pts, (0, 255, 0), thickness=2)
                
                # 画当前：孔 (蓝色)
                draw_overlay(frame, hole_pts, (255, 0, 0), thickness=2)
                
                # 画仿真：移动后的孔 (红色半透明)
                draw_overlay(frame, hole_simulated, (0, 0, 255), thickness=2, fill=True, alpha=0.5)

                # 画修正轨迹箭头 (从孔心 -> 轴心)
                c_s = tuple(np.mean(shaft_pts, axis=0).astype(int))
                c_h = tuple(np.mean(hole_pts, axis=0).astype(int))
                cv2.arrowedLine(frame, c_h, c_s, (0, 255, 255), 2, tipLength=0.2)

                text_lines = [
                    f"Error X, Y (px) : {error[0]:.1f}, {error[1]:.1f}",
                    f"Error Rz (deg)  : {np.degrees(error[2]):.1f}",
                    f"Error Rx (ratio): {error[3]:.3f}",
                    f"Error Z  (ratio): {error[4]:.3f}",
                    "-"*25,
                    f"CMD Vx, Vy : {action[0]:.4f}, {action[1]:.4f}",
                    f"CMD Vrz,Vrx: {action[2]:.4f}, {action[3]:.4f}",
                    f"CMD Vz     : {action[4]:.4f}"
                ]
                
                cv2.rectangle(frame, (10, 10), (320, 210), (0, 0, 0), -1)
                cv2.addWeighted(frame[10:210, 10:320], 0.5, frame[10:210, 10:320], 0.5, 0, frame[10:210, 10:320])
                
                y_offset = 35
                for line in text_lines:
                    cv2.putText(frame, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    y_offset += 22

            cv2.imshow("ZED RATDP Live Alignment", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    zed.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()