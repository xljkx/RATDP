import cv2
import numpy as np
import pyzed.sl as sl
from ultralytics import YOLO
import rtde_control
import sys

# ================= 配置区域 =================
MODEL_PATH = r"D:\Yolopose+\ratdp_project\Training_Results\ratdp_dual_class_parallel_loss3\weights\best.pt"
ROBOT_IP = "172.16.0.4"  

MAX_SPEED = 0.1       
ACCELERATION = 0.1    
CONF_THRESHOLD = 0.5  

# K_GAINS (X平移, Y平移, Rx旋转) - Ry通道已被废弃，不再受视觉控制
K_GAINS = [0.3, 0.3, 0.5]
J_SCALES = [0.001, 0.001, 1.0]

TOLERANCE_XY = 3    
TOLERANCE_RX = 0.03   # 叉乘求出的 sin(theta) 阈值，0.03约等于1.7度
# ==========================================

class GeometricRuleRobust:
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

        # 丢弃受遮挡影响的 Ry 计算
        return np.array([delta_cx, delta_cy, e_Rx], dtype=np.float32)

    def compute_action(self, keypoints):
        error = self.compute_error(keypoints)
        action = (self.K @ self.J) @ error
        return error, action

def extract_yolo_points(results):
    if not results or len(results[0].boxes) < 2:
        return None
    boxes = results[0].boxes.cls.cpu().numpy()
    kpts = results[0].keypoints.data.cpu().numpy()
    
    peg_idx = np.where(boxes == 0)[0]
    hole_idx = np.where(boxes == 1)[0]
    if len(peg_idx) == 0 or len(hole_idx) == 0:
        return None
        
    return np.vstack([kpts[peg_idx[0], :, :2], kpts[hole_idx[0], :, :2]])

def map_to_ur_speed(action_3d):
    v_cx, v_cy, v_Rx = action_3d

    ur_vx = -v_cy     
    ur_vy = -v_cx      
    ur_vz = 0.0       
    
    ur_rx = -v_Rx      # 左右倾斜
    ur_ry = 0.0       # 🛑 强制闭锁俯仰角 (防遮挡抖动)
    ur_rz = 0.0       

    speed_cmd = [
        np.clip(ur_vx, -MAX_SPEED, MAX_SPEED),
        np.clip(ur_vy, -MAX_SPEED, MAX_SPEED),
        np.clip(ur_vz, -MAX_SPEED, MAX_SPEED),
        np.clip(ur_rx, -MAX_SPEED, MAX_SPEED),
        np.clip(ur_ry, -MAX_SPEED, MAX_SPEED),
        np.clip(ur_rz, -MAX_SPEED, MAX_SPEED)
    ]
    return speed_cmd

def main():
    model = YOLO(MODEL_PATH)
    rule = GeometricRuleRobust(K_gains=K_GAINS, J_scales=J_SCALES)

    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
    except Exception as e:
        print(f"❌ 机械臂连接失败: {e}")
        sys.exit(1)

    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = 30
    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        rtde_c.disconnect()
        return

    image_zed = sl.Mat()
    runtime_params = sl.RuntimeParameters()
    is_moving = False

    try:
        while True:
            if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image_zed, sl.VIEW.LEFT)
                frame = cv2.cvtColor(image_zed.get_data(), cv2.COLOR_BGRA2BGR)

                results = model(frame, conf=CONF_THRESHOLD, verbose=False)
                kpts_8x2 = extract_yolo_points(results)
                
                status_color = (0, 0, 255)
                status_text = "PAUSED"
                
                if kpts_8x2 is not None:
                    error, action = rule.compute_action(kpts_8x2)
                    
                    is_aligned = (abs(error[0]) <= TOLERANCE_XY and
                                  abs(error[1]) <= TOLERANCE_XY and
                                  abs(error[2]) <= TOLERANCE_RX)
                    
                    ur_speed_cmd = map_to_ur_speed(action)

                    if is_moving:
                        if is_aligned:
                            rtde_c.speedStop()
                            is_moving = False
                            ur_speed_cmd = [0.0]*6 
                            status_color = (0, 255, 255)
                            status_text = "ALIGNED!"
                        else:
                            rtde_c.speedL(ur_speed_cmd, ACCELERATION, time=0.0)
                            status_color = (0, 255, 0)
                            status_text = "MOVING!"
                    else:
                        if is_aligned:
                            ur_speed_cmd = [0.0]*6
                            status_color = (0, 255, 255)
                            status_text = "ALIGNED!"
                    
                    shaft_pts = kpts_8x2[:4].astype(int)
                    hole_pts = kpts_8x2[4:].astype(int)
                    cv2.polylines(frame, [shaft_pts], True, (0, 255, 0), 2)
                    cv2.polylines(frame, [hole_pts], True, (255, 0, 0), 2)
                    
                    # 直观绘制中心轴线
                    top_m_s = tuple(np.mean(shaft_pts[0:2], axis=0).astype(int))
                    bot_m_s = tuple(np.mean(shaft_pts[2:4], axis=0).astype(int))
                    top_m_h = tuple(np.mean(hole_pts[0:2], axis=0).astype(int))
                    bot_m_h = tuple(np.mean(hole_pts[2:4], axis=0).astype(int))
                    cv2.line(frame, top_m_s, bot_m_s, (0, 255, 0), 2)
                    cv2.line(frame, top_m_h, bot_m_h, (255, 0, 0), 2)
                    
                    cv2.rectangle(frame, (10, 10), (370, 130), (0, 0, 0), -1)
                    cv2.addWeighted(frame[10:130, 10:370], 0.5, frame[10:130, 10:370], 0.5, 0, frame[10:130, 10:370])
                    
                    info_lines = [
                        f"Err X,Y (px) : {error[0]:.1f}, {error[1]:.1f}",
                        f"Err Rx (Cross): {error[2]:.3f}",
                        f"CMD Vrx       : {ur_speed_cmd[3]:.4f}"
                    ]
                    
                    y_offset = 35
                    for line in info_lines:
                        txt_col = (0, 255, 255) if is_aligned else (0, 255, 0) 
                        cv2.putText(frame, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, txt_col, 2)
                        y_offset += 30
                
                else:
                    if is_moving:
                        rtde_c.speedStop()
                    status_text = "TARGET LOST!"

                cv2.putText(frame, status_text, (400, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
                cv2.imshow("Robust 3D Visual Servo", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    if not is_aligned:
                        is_moving = not is_moving
                        if not is_moving:
                            rtde_c.speedStop()

    finally:
        rtde_c.speedStop()
        rtde_c.stopScript()
        rtde_c.disconnect()
        zed.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()