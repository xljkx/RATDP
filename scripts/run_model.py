import cv2
import numpy as np
import torch
import pyzed.sl as sl
from ultralytics import YOLO
import rtde_control
import rtde_receive
import sys

# 导入您已经写好的模块
from deploy_ratdp import RATDP_Deployer
from geo_rule import GeometricRuleRobust, extract_yolo_points # 包含双类别的关键点提取

# ================= 极简配置区域 =================
YOLO_MODEL_PATH = r"D:\Yolopose+\ratdp_project\Training_Results\ratdp_dual_class_parallel_loss3\weights\best.pt"
DIFFUSION_MODEL_PATH = r"D:\Yolopose+\ratdp_project\models_real2\ratdp_best.pth"
ROBOT_IP = "172.16.0.4"

CONF_THRESHOLD = 0.1
MAX_SPEED = 0.05
ACCELERATION = 0.8

# 几何规则增益
K_GAINS = [0.3, 0.3, 0.2]
J_SCALES = [0.001, 0.001, 1.0]
TOLERANCE_XY = 2.0  
TOLERANCE_RX = 0.03 
# ==========================================

def main():
    print("🔄 正在加载超强的大脑 (YOLO + Diffusion)...")
    yolo = YOLO(YOLO_MODEL_PATH)
    geo_rule = GeometricRuleRobust(K_GAINS, J_SCALES)
    deployer = RATDP_Deployer(DIFFUSION_MODEL_PATH)

    print("🤖 正在唤醒 UR 机械臂...")
    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    except Exception as e:
        print(f"❌ 机械臂连接失败: {e}")
        sys.exit(1)

    print("📷 正在打开 ZED 相机的眼睛...")
    zed = sl.Camera()
    init_params = sl.InitParameters(camera_resolution=sl.RESOLUTION.HD720, camera_fps=30)
    zed.open(init_params)

    image_zed = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    is_moving = False

    print("\n========================================")
    print("👉 将机械臂移到孔和轴附近...")
    print("👉 按下 's' 键：释放 AI 的控制权")
    print("👉 再次按 's'：暂停机械臂")
    print("👉 按下 'q' 键：安全退出")
    print("========================================")

    try:
        while True:
            if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image_zed, sl.VIEW.LEFT)
                frame = cv2.cvtColor(image_zed.get_data(), cv2.COLOR_BGRA2BGR)
                pose_6d = rtde_r.getActualTCPPose()

                # 1. 视觉感知
                results = yolo(frame, conf=CONF_THRESHOLD, verbose=False)
                kpts_8x2, confs_8 = extract_yolo_points(results)
                
                status_color = (0, 0, 255)
                status_text = "PAUSED (Press 's' to run)"
                
                if kpts_8x2 is not None:
                    # 2. 算粗动作 (Phase A 锚点)
                    error_3d, action_3d = geo_rule.compute_action(kpts_8x2)
                    a_coarse_6d = [action_3d[1], action_3d[0], 0.0, action_3d[2], 0.0, 0.0] 
                    
                    # 3. 扩散模型微操精修 (Phase B 大脑)
                    # 网络会看着画面，参考这个粗动作，吐出一个极其精准的 6D 速度
                    a_refined_6d = deployer.predict_action(frame, kpts_8x2, confs_8, a_coarse_6d, pose_6d)
                    
                    SAFE_RADIUS_PX = 25.0  # 定义绝对安全的对准半径 (像素)
                    
                    # 计算当前水平面偏差
                    xy_distance = np.sqrt(error_3d[0]**2 + error_3d[1]**2)
                    
                    # 读取 AI 大脑此时想输出的 Z 轴速度
                    ai_vz = a_refined_6d[2] 
                    
                    if xy_distance > SAFE_RADIUS_PX:
                        # 【状态1：未对准】
                        # 此时 AI 本身(因为被惩罚过)输出的 Vz 应该已经很小了
                        # 但为了 100% 物理安全，只要 AI 敢输出向下的速度(负数)，立刻被物理锁死！
                        if abs(ai_vz) > 0.001:
                            a_refined_6d[2] = 0.0 
                            cv2.putText(frame, f"Z-LOCKED (AI Vz: {ai_vz:.3f}->0)", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    else:
                        # 【状态2：已对准】
                        # 进入安全区！物理锁咔哒一声解开，完全信任 AI 大脑！
                        # 此时 AI 会利用图像特征，极其柔顺地自己往下盲插
                        cv2.putText(frame, f"Z-UNLOCKED! Inserting...", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # 检查是否达标
                    is_aligned = (abs(error_3d[0]) <= TOLERANCE_XY and
                                  abs(error_3d[1]) <= TOLERANCE_XY and
                                  abs(error_3d[2]) <= TOLERANCE_RX)

                    if is_moving:
                        if is_aligned:
                            rtde_c.speedStop()
                            is_moving = False
                            status_color = (0, 255, 255)
                            status_text = "✨ ALIGNED PERFECTLY!"
                        else:
                            # 4. 执行 AI 指令
                            safe_action = np.clip(a_refined_6d, -MAX_SPEED, MAX_SPEED)
                            rtde_c.speedL(safe_action, ACCELERATION, time=0.0)
                            status_color = (0, 255, 0)
                            status_text = "AI CONTROLLING..."
                            
                    # --- 在画面上打印 AI 的想法，供您直观感受 ---
                    cv2.putText(frame, f"Coarse Vx, Vy: {a_coarse_6d[0]:.4f}, {a_coarse_6d[1]:.4f}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)
                    cv2.putText(frame, f"AI Refined Vx, Vy: {a_refined_6d[0]:.4f}, {a_refined_6d[1]:.4f}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    if abs(a_refined_6d[2]) > 0.001:
                        cv2.putText(frame, f"AI Z-Drop: {a_refined_6d[2]:.4f}", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2) # 重点看它会不会自己往下插

                    # 画一下框和点
                    peg_pts = kpts_8x2[:4].astype(int)
                    hole_pts = kpts_8x2[4:].astype(int)
                    cv2.polylines(frame, [peg_pts], True, (0, 255, 0), 2)
                    cv2.polylines(frame, [hole_pts], True, (255, 0, 0), 2)
                
                else:
                    if is_moving:
                        rtde_c.speedStop()
                    status_text = "TARGET LOST!"

                cv2.putText(frame, status_text, (350, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
                cv2.imshow("RATDP Live Showcase", frame)
                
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
        rtde_c.disconnect()
        rtde_r.disconnect()
        zed.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()