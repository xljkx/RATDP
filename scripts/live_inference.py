import cv2
import numpy as np
from ultralytics import YOLO

# ================= 配置区域 =================
# 1. 模型权重路径 (请修改为您训练出的 best.pt 的绝对路径)
MODEL_PATH = r"D:\Yolopose+\ratdp_project\Training_Results\ratdp_dual_class_parallel_loss3\weights\best.pt"

# 2. 视频源设置
#   0: 默认电脑自带摄像头 / 外接 USB 摄像头
#   或者写视频文件路径: r"D:\test_video.mp4"
VIDEO_SOURCE = 0  

# 3. 置信度阈值 (低于此置信度的框不显示)
CONF_THRESHOLD = 0.5
# ==========================================

def main():
    print(f"🔄 正在加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("✅ 模型加载成功！")

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"❌ 无法打开视频源: {VIDEO_SOURCE}")
        return

    # 设置摄像头分辨率 (尽量和训练时的 imgsz 比例保持一致，如 1280x720 或 640x480)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("🎥 实时推理已启动！按 'q' 键退出。")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ 无法获取画面或视频播放结束。")
            break

        # ---------------------------------------------------------
        # 1. 执行 YOLO 推理
        # ---------------------------------------------------------
        # stream=True 对于实时视频流内存更友好
        results = model(frame, conf=CONF_THRESHOLD, verbose=False) 
        
        # 获取当前帧的预测结果 (因为 batch=1，所以取 results[0])
        result = results[0]

        # ---------------------------------------------------------
        # 2. 自定义可视化 (Custom Visualization)
        # ---------------------------------------------------------
        # 我们不使用 result.plot()，而是自己画，为了突显上下边缘平行法则
        if result.boxes and result.keypoints:
            boxes = result.boxes.xyxy.cpu().numpy()      # [N, 4]
            clss = result.boxes.cls.cpu().numpy()        # [N]
            confs = result.boxes.conf.cpu().numpy()      # [N]
            kpts = result.keypoints.data.cpu().numpy()   # [N, 4, 3] (4个点，每个点x,y,conf)

            for i in range(len(boxes)):
                cls_id = int(clss[i])
                box = boxes[i]
                kp = kpts[i]
                
                # 区分轴和孔的颜色: 轴(0)用绿色，孔(1)用蓝色
                color = (0, 255, 0) if cls_id == 0 else (255, 0, 0)
                label = "Peg" if cls_id == 0 else "Hole"
                
                # ① 画 Bounding Box
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # 写标签和置信度
                text = f"{label} {confs[i]:.2f}"
                cv2.putText(frame, text, (x1, max(y1 - 10, 0)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # ② 画关键点和上下平行的边缘线
                pts = []
                for j in range(4): # 我们配置了 4 个点
                    px, py, p_conf = kp[j]
                    pts.append((int(px), int(py)) if p_conf > 0.3 else None)
                    
                    if p_conf > 0.3:
                        # 用红色实心圆画点，并标上序号 0,1,2,3
                        cv2.circle(frame, (int(px), int(py)), 4, (0, 0, 255), -1)
                        cv2.putText(frame, str(j), (int(px) + 5, int(py) - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # ③ 高亮连线：上边缘 (p1->p2) 即 0->1, 下边缘 (p4->p3) 即 3->2
                line_color = (0, 255, 255) # 黄色高亮显示平行边缘
                
                # 画上边缘 (点0 到 点1)
                if pts[0] and pts[1]:
                    cv2.line(frame, pts[0], pts[1], line_color, 2)
                
                # 画下边缘 (点3 到 点2)
                if pts[2] and pts[3]:
                    cv2.line(frame, pts[3], pts[2], line_color, 2)
                    
                # 为了看起来是个完整的框，画上左右边缘 (使用虚线或细线，表示不参与平行约束)
                side_color = (100, 100, 100) # 灰色细线
                if pts[0] and pts[3]:
                    cv2.line(frame, pts[0], pts[3], side_color, 1)
                if pts[1] and pts[2]:
                    cv2.line(frame, pts[1], pts[2], side_color, 1)

        # ---------------------------------------------------------
        # 3. 显示画面
        # ---------------------------------------------------------
        cv2.imshow("RATDP Live Inference", frame)

        # 按 'q' 键退出循环
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    print("🛑 推理已结束。")

if __name__ == "__main__":
    main()