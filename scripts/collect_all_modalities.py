import os
import cv2
import numpy as np
import socket
import struct
import time
import threading
import pygame
import pyzed.sl as sl
import rtde_receive
import rtde_control
import sys
from collections import deque
import matplotlib.pyplot as plt
from ultralytics import YOLO

# 导入您写好的几何规则模块
try:
    from geo_rule import GeometricRuleRobust, extract_yolo_points
except ImportError:
    print("❌ 错误：找不到 geo_rule.py，请确保该文件在同级目录下。")
    sys.exit()

# ================= 1. 配置区域 =================
# 📂 路径配置
DATASET_DIR = r"D:\Yolopose+\ratdp_project\dataset_cleaned"
MODEL_PATH = r"D:\Yolopose+\ratdp_project\Training_Results\ratdp_dual_class_parallel_loss3\weights\best.pt"

# 🤖 硬件 IP 配置
ROBOT_IP = "172.16.0.4"
HOST_SENSOR = "172.16.0.5" # 坤为传感器 IP
PORT_SENSOR = 5152

# 🎮 遥操作控制参数 (复用您的习惯)
MAX_SPEED = 0.005      # X/Y 水平最大速度 (m/s)` QAS`
MAX_SPEED_Z = 0.005    # Z 下插最大速度 (出于安全，下插建议更慢)
MAX_ROT_SPEED = 0.1   # 最大旋转速度 (rad/s)
ACCELERATION = 0.5    # 机械臂加速度
DEADZONE = 0.15       # 手柄摇杆死区

# 📐 几何规则参数
K_GAINS = [0.3, 0.3, 0.2]
J_SCALES = [0.001, 0.001, 1.0]
CONF_THRESHOLD = 0.5

# 📡 坤为传感器协议配置
INIT_COMMAND = bytes([0x48, 0xAA, 0x0D, 0x0A])
PACKET_START = bytes([0x48, 0xAA])
PACKET_END = bytes([0x0D, 0x0A])
PACKET_LENGTH = 28
STRUCT_FORMAT = '<ffffff'

# ================= 2. 全局状态变量 =================
running = True

# 跨线程控制信号 (手柄 -> 主线程)
trigger_start_record = False
trigger_stop_record = False

current_forces_ur_frame = np.zeros(6) # UR 基坐标系下的净力/力矩

# 传感器归零变量
INITIAL_ZEROING_SAMPLES = 20
sensor_offset = np.zeros(6)
zero_accumulator = np.zeros(6)
zero_count = 0
is_zeroing = True

# 绘图历史队列 (最近100帧)
PLOT_WINDOW = 100
history_f = deque(maxlen=PLOT_WINDOW)
history_m = deque(maxlen=PLOT_WINDOW)
for _ in range(PLOT_WINDOW):
    history_f.append(np.zeros(3))
    history_m.append(np.zeros(3))

# ================= 3. 力传感器独立读取线程 =================
def force_sensor_thread():
    global current_forces_ur_frame, running, is_zeroing, sensor_offset, zero_accumulator, zero_count
    
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(5)
    try:
        print(f"🔌 [Sensor] 连接力传感器 {HOST_SENSOR}:{PORT_SENSOR}...")
        s.connect((HOST_SENSOR, PORT_SENSOR))
        s.sendall(INIT_COMMAND)
        s.settimeout(None)
        print("✅ [Sensor] 力传感器连接成功！")
    except Exception as e:
        print(f"❌ [Sensor] 力传感器连接失败: {e}")
        running = False
        return

    recv_buffer = b''
    print("⏳ [Sensor] 正在采集初始样本进行归零 (请保持传感器无负载)...")
    
    while running:
        try:
            data_chunk = s.recv(1024)
            if not data_chunk: break
            recv_buffer += data_chunk

            while len(recv_buffer) >= PACKET_LENGTH:
                start_index = recv_buffer.find(PACKET_START)
                if start_index == -1:
                    recv_buffer = recv_buffer[-2:]
                    break
                if start_index > 0:
                    recv_buffer = recv_buffer[start_index:]
                if len(recv_buffer) < PACKET_LENGTH:
                    break

                packet = recv_buffer[:PACKET_LENGTH]
                if packet.endswith(PACKET_END):
                    payload = packet[2:-2]
                    raw_values = np.array(struct.unpack(STRUCT_FORMAT, payload))

                    if is_zeroing:
                        zero_accumulator += raw_values
                        zero_count += 1
                        if zero_count >= INITIAL_ZEROING_SAMPLES:
                            sensor_offset = zero_accumulator / INITIAL_ZEROING_SAMPLES
                            is_zeroing = False
                            print(f"✅ [Sensor] 归零完成! 偏移量: {np.round(sensor_offset, 2)}")
                    else:
                        net_force = raw_values - sensor_offset
                        # 转换到 UR 基坐标系 (依据您此前的规则)
                        f_ur = np.zeros(6)
                        XY_FORCE_GAIN = 5.0  # 将 X 和 Y 方向的受力放大 5 倍
                        
                        # 映射并放大 X 和 Y (基于您的坐标变换规则)
                        f_ur[0] = -net_force[1] * XY_FORCE_GAIN  
                        f_ur[1] = -net_force[0] * XY_FORCE_GAIN 
                        f_ur[2] = -net_force[2]  
                        f_ur[3] = -net_force[4]  
                        f_ur[4] = -net_force[3]  
                        f_ur[5] = -net_force[5]  
                        current_forces_ur_frame = f_ur 

                    recv_buffer = recv_buffer[PACKET_LENGTH:]
                else:
                    recv_buffer = recv_buffer[2:]

        except Exception as e:
            if running: print(f"❌ [Sensor] 读取异常: {e}")
            break
    try: s.close()
    except: pass
    print("🔌 [Sensor] 线程已退出。")

# ================= 4. 融合导纳控制的手柄线程 (共享控制) =================
def gamepad_thread(rtde_c):
    global running, trigger_start_record, trigger_stop_record, current_forces_ur_frame
    
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("❌ [Gamepad] 未检测到手柄！")
        running = False
        return
        
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"🎮 [Gamepad] 成功连接手柄: {joystick.get_name()} (已开启导纳辅助)")

    def apply_deadzone(val, deadzone=DEADZONE):
        return 0.0 if abs(val) < deadzone else val

    # 🌟 从您的 UR3Daona.py 移植的导纳参数 (质量 M 和 阻尼 D)
    M = np.diag([3.0, 3.0, 2.0, 0.2, 0.2, 0.2])  
    D = np.diag([80.0, 80.0, 80.0, 5.0, 5.0, 5.0]) 
    M_inv = np.linalg.inv(M)
    
    v_adm = np.zeros(6) # 导纳产生的补偿速度
    dt = 0.01 # 控制周期 (100Hz)
    
    # 力的死区，防止传感器底噪导致机械臂在悬空时自己漂移
    FORCE_DEADZONE = 2.0 # N
    TORQUE_DEADZONE = 0.5 # Nm

    while running:
        # 1. 处理按键事件 (录制控制)
        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == 0: trigger_start_record = True
                elif event.button == 1: trigger_stop_record = True
                elif event.button == 3: running = False

        # 2. 读取手柄摇杆 (人类意图 V_gamepad)
        left_x = joystick.get_axis(1)
        left_y = joystick.get_axis(0)
        right_x = joystick.get_axis(2) 
        hat = joystick.get_hat(0)

        vx_human = apply_deadzone(left_x) * MAX_SPEED * -1.0
        vy_human = apply_deadzone(left_y) * MAX_SPEED * -1.0 
        vz_human = apply_deadzone(hat[1]) * MAX_SPEED_Z 
        rx_human = apply_deadzone(right_x) * MAX_ROT_SPEED
        
        v_human = np.array([vx_human, vy_human, vz_human, rx_human, 0.0, 0.0])

        # 3. 读取当前受力并计算导纳补偿 (物理法则 V_adm)
        f_ext = current_forces_ur_frame.copy()
        
        # 施加力觉死区：只有真正撞到孔壁（力大于阈值），才触发导纳退让
        for i in range(3):
            f_ext[i] = 0.0 if abs(f_ext[i]) < FORCE_DEADZONE else f_ext[i]
        for i in range(3, 6):
            f_ext[i] = 0.0 if abs(f_ext[i]) < TORQUE_DEADZONE else f_ext[i]

        # 导纳核心公式：M*dv/dt + D*v = F_ext  =>  dv/dt = M_inv * (F_ext - D*v)
        accel = M_inv.dot(f_ext - D.dot(v_adm))
        v_adm = v_adm + accel * dt
        
        # 导纳速度安全限制 (防止补偿过猛)
        v_adm_clipped = np.clip(v_adm, -0.03, 0.03) 

        # 4. 共享控制：人类意图 + 导纳顺应 = 最终指令
        # 只有在按住 RB 扳机键 (Button 5) 时才允许输出动作
        if joystick.get_button(5):
            v_final = v_human + v_adm_clipped
        else:
            v_final = np.zeros(6)
            v_adm = np.zeros(6) # 松开扳机时，清空导纳动量缓存

        # 5. 下发指令给机械臂
        if np.any(np.abs(v_final) > 0.0001):
            rtde_c.speedL(v_final.tolist(), ACCELERATION, time=0.0)
        else:
            rtde_c.speedStop()

        time.sleep(dt)

    rtde_c.speedStop()
    pygame.quit()
    print("🎮 [Gamepad] 线程已退出。")

# ================= 5. 数据保存管理器 (兼容格式) =================
class DataSaver:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        # 获取最新的 Episode 编号
        existing = [d for d in os.listdir(save_dir) if d.startswith("episode_")]
        self.episode_idx = max([int(d.split('_')[1]) for d in existing]) + 1 if existing else 0
        self.reset_buffers()

    def reset_buffers(self):
        self.images = []
        self.expert_actions = []
        self.coarse_actions = []
        self.tcp_poses = []
        self.keypoints_2d = []
        self.forces = [] # 🌟 新增力觉缓存

    def add_step(self, img, expert_a, coarse_a, pose, kpts, force):
        self.images.append(img)
        self.expert_actions.append(expert_a)
        self.coarse_actions.append(coarse_a)
        self.tcp_poses.append(pose)
        # kpts 在这版代码里，我们只取 [8, 2] 的坐标，抛弃 conf，以彻底兼容您的老格式
        self.keypoints_2d.append(kpts[:, :2]) 
        self.forces.append(force) # 🌟 记录力觉

    def save_episode(self):
        if len(self.images) == 0:
            print("⚠️ 未记录任何有效帧，跳过保存。")
            return
            
        ep_dir = os.path.join(self.save_dir, f"episode_{self.episode_idx:04d}")
        img_dir = os.path.join(ep_dir, "images")
        os.makedirs(img_dir)

        print(f"💾 正在保存 Episode {self.episode_idx} (共 {len(self.images)} 帧)...")
        
        for i, img in enumerate(self.images):
            cv2.imwrite(os.path.join(img_dir, f"{i:04d}.jpg"), img)
            
        np.savez_compressed(
            os.path.join(ep_dir, "data.npz"),
            expert_actions=np.array(self.expert_actions, dtype=np.float32),
            coarse_actions=np.array(self.coarse_actions, dtype=np.float32),
            tcp_poses=np.array(self.tcp_poses, dtype=np.float32),
            keypoints=np.array(self.keypoints_2d, dtype=np.float32),
            force=np.array(self.forces, dtype=np.float32) # 🌟 写入力觉数据
        )
        print(f"✅ Episode {self.episode_idx} 保存成功！\n")
        
        self.episode_idx += 1
        self.reset_buffers()

# ================= 6. 主采集线程 (视觉 + 同步 + 绘图) =================
def main():
    global running, current_forces_ur_frame, trigger_start_record, trigger_stop_record
    
    print("\n" + "="*50)
    print("🚀 RATDP 全模态专家数据采集系统")
    print("="*50)
    
    # 1. 初始化硬件
    print("🤖 正在连接 UR 机械臂...")
    rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
    rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)
    
    # 2. 启动后台线程
    threading.Thread(target=force_sensor_thread, daemon=True).start()
    threading.Thread(target=gamepad_thread, args=(rtde_c,), daemon=True).start()

    # 3. 初始化视觉与 AI
    print("📷 正在初始化 ZED 相机...")
    zed = sl.Camera()
    init_params = sl.InitParameters(camera_resolution=sl.RESOLUTION.HD720, camera_fps=30)
    zed.open(init_params)
    image_zed = sl.Mat()
    runtime_params = sl.RuntimeParameters()

    print(f"🔄 正在加载 YOLO 模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    geo_rule = GeometricRuleRobust(K_GAINS, J_SCALES)
    saver = DataSaver(DATASET_DIR)

    # 4. 初始化 Matplotlib 实时波形图
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 7))
    fig.canvas.manager.set_window_title('Live Force Monitor')
    x_data = np.arange(PLOT_WINDOW)
    line_fx, = ax1.plot(x_data, np.zeros(PLOT_WINDOW), 'r-', label='Fx')
    line_fy, = ax1.plot(x_data, np.zeros(PLOT_WINDOW), 'g-', label='Fy')
    line_fz, = ax1.plot(x_data, np.zeros(PLOT_WINDOW), 'b-', label='Fz')
    ax1.set_ylim(-40, 40); ax1.legend(loc='upper right', ncol=3); ax1.grid(True); ax1.set_ylabel("Force (N)")
    line_mx, = ax2.plot(x_data, np.zeros(PLOT_WINDOW), 'r--', label='Mx')
    line_my, = ax2.plot(x_data, np.zeros(PLOT_WINDOW), 'g--', label='My')
    line_mz, = ax2.plot(x_data, np.zeros(PLOT_WINDOW), 'b--', label='Mz')
    ax2.set_ylim(-8, 8); ax2.legend(loc='upper right', ncol=3); ax2.grid(True); ax2.set_ylabel("Torque (Nm)")

    print("\n========================================")
    print("🎮 采集指南 (与老版本一致):")
    print("  🔴 按 【A键】: 开始录制")
    print("  ⬛ 按 【B键】: 停止录制并保存")
    print("  🛑 按 【Y键】: 安全退出系统")
    print("========================================\n")

    is_recording = False
    plot_refresh = 0

    while running:
        if is_zeroing:
            plt.pause(0.1)
            continue

        plt.pause(0.001) # 维持图表响应

        # 检查手柄按键信号
        if trigger_start_record:
            if not is_recording:
                print("⏺️ 录制开始！请控制机械臂进行下插。")
                is_recording = True
                saver.reset_buffers()
            trigger_start_record = False
            
        if trigger_stop_record:
            if is_recording:
                print("⏹️ 录制结束！正在处理数据...")
                is_recording = False
                saver.save_episode()
            trigger_stop_record = False

        if zed.grab(runtime_params) == sl.ERROR_CODE.SUCCESS:
            zed.retrieve_image(image_zed, sl.VIEW.LEFT)
            frame = cv2.cvtColor(image_zed.get_data(), cv2.COLOR_BGRA2BGR)
            
            # 获取绝对同步的硬件状态
            pose_6d = rtde_r.getActualTCPPose()
            # 🌟 专家动作真理标签：此时此刻法兰盘的真实物理速度
            actual_speed_6d = rtde_r.getActualTCPSpeed() 
            cur_force = current_forces_ur_frame.copy()

            # 刷新波形图
            history_f.append(cur_force[:3])
            history_m.append(cur_force[3:])
            plot_refresh += 1
            if plot_refresh % 3 == 0:
                f_arr, m_arr = np.array(history_f), np.array(history_m)
                line_fx.set_ydata(f_arr[:, 0]); line_fy.set_ydata(f_arr[:, 1]); line_fz.set_ydata(f_arr[:, 2])
                line_mx.set_ydata(m_arr[:, 0]); line_my.set_ydata(m_arr[:, 1]); line_mz.set_ydata(m_arr[:, 2])
                fig.canvas.draw_idle()
                fig.canvas.flush_events()

            # 只有在录制状态才执行耗时的 YOLO 推理，保证待机时极度流畅
            if is_recording:
                results = model(frame, conf=CONF_THRESHOLD, verbose=False)
                # 这版 extract_yolo_points 会返回坐标和置信度，但下面保存时我们会剔除置信度
                kpts_8x2_raw, _ = extract_yolo_points(results) 
                
                if kpts_8x2_raw is not None:
                    # 获取视觉粗动作规则
                    error_3d, action_3d = geo_rule.compute_action(kpts_8x2_raw)
                    coarse_cmd = [-action_3d[1], -action_3d[0], 0.0, action_3d[2], 0.0, 0.0]
                    
                    # 存入 Buffer，加入力觉信息！
                    saver.add_step(
                        img=frame.copy(), 
                        expert_a=actual_speed_6d, # 真实速度标签
                        coarse_a=coarse_cmd, 
                        pose=pose_6d, 
                        kpts=kpts_8x2_raw, 
                        force=cur_force           # 🌟 新增力觉！
                    )
                    cv2.rectangle(frame, (5, 5), (1275, 715), (0, 255, 0), 5)
                else:
                    cv2.rectangle(frame, (5, 5), (1275, 715), (0, 0, 255), 5)
                    cv2.putText(frame, "TARGET LOST! Frame Drop.", (500, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # UI 状态显示
            status_txt = "RECORDING" if is_recording else "IDLE (Press 'A' to Start)"
            status_color = (0, 0, 255) if is_recording else (0, 255, 0)
            cv2.putText(frame, status_txt, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
            
            # 实时显示 Z 轴受力
            cv2.putText(frame, f"Fz: {cur_force[2]:.2f} N", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 100, 100), 3)
            
            if is_recording:
                cv2.putText(frame, f"Frames: {len(saver.images)}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("RATDP Live Collector", frame)
            
            # 虽然主要用手柄，但保留键盘 Q 退出作为备用
            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False
                break

    # 退出清理
    print("\n正在安全断开系统...")
    plt.ioff()
    plt.close()
    rtde_c.speedStop()
    rtde_c.disconnect()
    rtde_r.disconnect()
    zed.close()
    cv2.destroyAllWindows()
    print("✅ 系统已完全关闭。")

if __name__ == "__main__":
    main()