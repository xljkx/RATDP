import cv2
import numpy as np
import pyzed.sl as sl
from ultralytics import YOLO
import rtde_control
import rtde_receive
import pygame
import time
import os
import sys

# ================= 配置区域 =================
# 1. 模型与硬件路径
MODEL_PATH = r"D:\Yolopose+\ratdp_project\Training_Results\ratdp_dual_class_parallel_loss3\weights\best.pt"
ROBOT_IP = "172.16.0.4"

# 新增：YOLO 置信度阈值 (过滤掉不确定的识别噪点)
CONF_THRESHOLD = 0.5

# 2. 遥操作控制参数 (专家操作速度)
MAX_SPEED = 0.05      # 采集数据时速度建议调小，保证操作精细 (m/s)
MAX_ROT_SPEED = 0.1   # 最大旋转速度 (rad/s)
ACCELERATION = 0.1    # 机械臂加速度
DEADZONE = 0.15       # 手柄摇杆死区 (防止手柄漂移导致机械臂乱动)

# 3. 几何规则参数 (生成 a_coarse 锚点)
K_GAINS = [0.3, 0.3, 0.2]
J_SCALES = [0.001, 0.001, 1.0]

# 4. 数据保存路径
SAVE_DIR = r"D:\Yolopose+\ratdp_project\dataset2"
# ==========================================

class GamepadController:
    """手柄遥操作控制器"""
    def __init__(self):
        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() == 0:
            print("❌ 未检测到游戏手柄！请连接 Xbox/PS 等手柄后重试。")
            sys.exit(1)
        
        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        print(f"🎮 成功连接手柄: {self.joystick.get_name()}")
        
        # 状态变量
        self.is_recording = False
        self.exit_flag = False

    def get_expert_action(self):
        """
        读取手柄摇杆，映射为 6D 速度指令 [vx, vy, vz, rx, ry, rz]
        ⚠️ 映射关系(以Xbox手柄为例)：
        - 左摇杆 上下: Y轴平移 (vy)
        - 左摇杆 左右: X轴平移 (vx)
        - 右摇杆 上下: Z轴平移 (vz, 下降插孔)
        - 右摇杆 左右: Rx 旋转 (左右倾斜)
        """
        pygame.event.pump() # 更新手柄事件
        
        # 获取摇杆数值 (-1.0 到 1.0)
        left_x = self.joystick.get_axis(1)
        left_y = self.joystick.get_axis(0)
        right_x = self.joystick.get_axis(2) # 某些手柄右摇杆X是 axis 2 或 3
        right_y = self.joystick.get_axis(3) # 某些手柄右摇杆Y是 axis 3 或 4
        hat = self.joystick.get_hat(0)
        
        # 处理死区
        def apply_deadzone(val):
            return 0.0 if abs(val) < DEADZONE else val

        # 速度映射 (根据您的相机与基座实际方向，可能需要修改正负号)
        vx = apply_deadzone(left_x) * MAX_SPEED * -1.0
        vy = apply_deadzone(left_y) * MAX_SPEED * -1.0 # 摇杆推上通常是负值，取反
        vz = apply_deadzone(hat[1]) * MAX_SPEED 
        
        rx = apply_deadzone(right_x) * MAX_ROT_SPEED
        ry = 0.0 # 锁定前后倾斜
        rz = 0.0 # 锁定 Z 轴旋转

        return [vx, vy, vz, rx, ry, rz]

    def check_buttons(self):
        """检查按键状态：A键开始录制，B键停止录制，Y键退出"""
        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == 0: # A 键 (或 PS 的 ✖)
                    if not self.is_recording:
                        self.is_recording = True
                elif event.button == 1: # B 键 (或 PS 的 ⭕)
                    if self.is_recording:
                        self.is_recording = False
                elif event.button == 3: # Y 键 (或 PS 的 🔺)
                    self.exit_flag = True

class GeometricRuleRobust:
    """复用 Phase A 的核心几何规则，用于在后台计算 a_coarse"""
    def __init__(self, K_gains, J_scales):
        self.K = np.diag(K_gains)
        self.J = np.diag(J_scales)

    def compute_coarse_action(self, keypoints):
        p1_s, p2_s, p3_s, p4_s = keypoints[0], keypoints[1], keypoints[2], keypoints[3]
        p1_h, p2_h, p3_h, p4_h = keypoints[4], keypoints[5], keypoints[6], keypoints[7]

        top_mid_s = (p1_s + p2_s) / 2.0
        bot_mid_s = (p3_s + p4_s) / 2.0
        top_mid_h = (p1_h + p2_h) / 2.0
        bot_mid_h = (p3_h + p4_h) / 2.0

        delta_cx = top_mid_s[0] - bot_mid_h[0]  
        delta_cy = top_mid_s[1] - bot_mid_h[1]  

        vec_s = top_mid_s - bot_mid_s  
        vec_h = top_mid_h - bot_mid_h  
        len_s = np.linalg.norm(vec_s)
        len_h = np.linalg.norm(vec_h)
        
        cross_prod = (vec_s[0] * vec_h[1]) - (vec_s[1] * vec_h[0])
        e_Rx = cross_prod / (len_s * len_h + 1e-8)

        error = np.array([delta_cx, delta_cy, e_Rx], dtype=np.float32)
        action_3d = (self.K @ self.J) @ error
        
        # 映射成标准的 6D a_coarse 格式
        return [
            -action_3d[1],  # ur_vx
            -action_3d[0],  # ur_vy
            0.0,            # ur_vz
            action_3d[2],   # ur_rx
            0.0,            # ur_ry
            0.0             # ur_rz
        ]

class DataSaver:
    """管理一次装配轨迹 (Episode) 的数据保存"""
    def __init__(self, save_dir):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        self.episode_idx = len(os.listdir(save_dir))
        self.reset_buffers()

    def reset_buffers(self):
        self.images = []
        self.expert_actions = []
        self.coarse_actions = []
        self.tcp_poses = []
        self.keypoints_2d = []

    def add_step(self, img, expert_a, coarse_a, pose, kpts):
        self.images.append(img)
        self.expert_actions.append(expert_a)
        self.coarse_actions.append(coarse_a)
        self.tcp_poses.append(pose)
        self.keypoints_2d.append(kpts)

    def save_episode(self):
        if len(self.images) == 0:
            return
            
        ep_dir = os.path.join(self.save_dir, f"episode_{self.episode_idx:04d}")
        img_dir = os.path.join(ep_dir, "images")
        os.makedirs(img_dir)

        print(f"💾 正在保存 Episode {self.episode_idx} (共 {len(self.images)} 帧)...")
        
        # 1. 保存图片
        for i, img in enumerate(self.images):
            cv2.imwrite(os.path.join(img_dir, f"{i:04d}.jpg"), img)
            
        # 2. 保存矢量数据
        np.savez_compressed(
            os.path.join(ep_dir, "data.npz"),
            expert_actions=np.array(self.expert_actions, dtype=np.float32),
            coarse_actions=np.array(self.coarse_actions, dtype=np.float32),
            tcp_poses=np.array(self.tcp_poses, dtype=np.float32),
            keypoints=np.array(self.keypoints_2d, dtype=np.float32)
        )
        print(f"✅ Episode {self.episode_idx} 保存成功！\n")
        
        self.episode_idx += 1
        self.reset_buffers()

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

def main():
    print(f"🔄 正在加载 YOLO 模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    geo_rule = GeometricRuleRobust(K_GAINS, J_SCALES)
    saver = DataSaver(SAVE_DIR)
    gamepad = GamepadController()

    print(f"🤖 正在连接 UR 机械臂...")
    try:
        rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    except Exception as e:
        print(f"❌ 机械臂连接失败: {e}")
        sys.exit(1)

    print("📷 正在初始化 ZED 相机...")
    zed = sl.Camera()
    init_params = sl.InitParameters()
    init_params.camera_resolution = sl.RESOLUTION.HD720
    init_params.camera_fps = 30
    zed.open(init_params)

    image_zed = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    print("\n========================================")
    print("✅ 数据采集系统就绪！")
    print("🎮 操作说明 (基于普通手柄):")
    print("   左摇杆: 控制平移 (X/Y)")
    print("   右摇杆: 控制下降 (Z) 和 倾斜 (Rx)")
    print("🔴 按 【A键】: 开始录制新的一段装配轨迹")
    print("⬛ 按 【B键】: 停止录制并保存数据")
    print("🛑 按 【Y键】: 退出系统")
    print("========================================\n")

    was_recording = False
    
    try:
        while not gamepad.exit_flag:
            gamepad.check_buttons()
            
            # 检测录制状态的切换 (边沿检测)
            if gamepad.is_recording and not was_recording:
                print("⏺️  录制开始！请控制机械臂完成装配。")
            elif not gamepad.is_recording and was_recording:
                print("⏹️  录制结束！")
                rtde_c.speedStop()
                saver.save_episode()
            
            was_recording = gamepad.is_recording

            # 获取专家动作 (就算没录制，手柄也能一直控制机械臂测试手感)
            expert_cmd = gamepad.get_expert_action()
            
            # 如果手柄有输入，驱动机械臂
            if np.any(np.abs(expert_cmd) > 0.001):
                rtde_c.speedL(expert_cmd, ACCELERATION, time=0.0)
            else:
                rtde_c.speedStop()

            if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
                zed.retrieve_image(image_zed, sl.VIEW.LEFT)
                frame = cv2.cvtColor(image_zed.get_data(), cv2.COLOR_BGRA2BGR)
                pose_6d = rtde_r.getActualTCPPose()

                # 只有在录制状态才执行耗时的 YOLO 推理和数据存储
                if gamepad.is_recording:
                    results = model(frame, conf=CONF_THRESHOLD, verbose=False)
                    kpts_8x2 = extract_yolo_points(results)
                    
                    if kpts_8x2 is not None:
                        # 1. 计算后台的粗动作 (Diffusion 模型的锚点条件)
                        coarse_cmd = geo_rule.compute_coarse_action(kpts_8x2)
                        
                        # 2. 将数据存入 Buffer
                        saver.add_step(
                            img=frame.copy(), 
                            expert_a=expert_cmd, 
                            coarse_a=coarse_cmd, 
                            pose=pose_6d, 
                            kpts=kpts_8x2
                        )
                        
                        # 在画面上画绿框提示正在录制有效数据
                        cv2.rectangle(frame, (5, 5), (1275, 715), (0, 255, 0), 5)
                    else:
                        # 目标丢失时不记录此帧，并给出警告红框
                        cv2.rectangle(frame, (5, 5), (1275, 715), (0, 0, 255), 5)
                        cv2.putText(frame, "TARGET LOST! Frame Drop.", (500, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # ================= UI 状态显示 =================
                status_txt = "RECORDING" if gamepad.is_recording else "IDLE"
                status_color = (0, 0, 255) if gamepad.is_recording else (0, 255, 0)
                cv2.putText(frame, status_txt, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 4)
                
                cmd_txt = f"Expert Vx:{expert_cmd[0]:.3f} Vy:{expert_cmd[1]:.3f} Vz:{expert_cmd[2]:.3f}"
                cv2.putText(frame, cmd_txt, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                if gamepad.is_recording:
                    cv2.putText(frame, f"Frames: {len(saver.images)}", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow("RATDP Data Collector", frame)
                
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n🛑 键盘强制中断...")
        
    finally:
        print("正在断开系统...")
        rtde_c.speedStop()
        rtde_c.stopScript()
        rtde_c.disconnect()
        rtde_r.disconnect()
        zed.close()
        pygame.quit()
        cv2.destroyAllWindows()
        print("✅ 采集系统安全关闭。")

if __name__ == "__main__":
    main()