import json
import os
import glob
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 请将这里修改为您实际的文件夹路径
JSON_DIR = r"D:\Yolopose+\ratdp_project\data\real_world\all_data" 
TXT_DIR  = r"D:\Yolopose+\ratdp_project\data\real_world\labels"

# 2. 定义轴 (Peg) 的配置 -> Class 0
PEG_CONFIG = {
    'class_id': 0,
    'box_label': 'peg',          # LabelMe 中轴的矩形框名称
    'kpts': ['p1_s', 'p2_s', 'p3_s', 'p4_s']  # 必须遵守此顺序
}

# 3. 定义孔 (Hole) 的配置 -> Class 1
HOLE_CONFIG = {
    'class_id': 1,
    'box_label': 'hole',         # LabelMe 中孔的矩形框名称
    'kpts': ['p1_h', 'p2_h', 'p3_h', 'p4_h']  # 必须遵守此顺序
}

# 每个目标的最大关键点数
MAX_KPTS = 4 
# ==========================================

def convert_bbox(size, box):
    """ 将 xyxy 转换为 YOLO 格式的 cx cy w h (归一化到 0-1) """
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def process_object(shape_data, img_width, img_height, config, filename):
    """ 处理单个物体的转换逻辑 (解析框和点) """
    output_str = ""
    
    # --- 1. 提取所有关键点并判断可见性 ---
    kpt_dict = {}
    x_coords, y_coords = [], []
    
    for shape in shape_data:
        if shape['shape_type'] == 'point':
            raw_label = shape['label']
            
            # 核心逻辑：判断是否带有 _occ 后缀
            is_occluded = raw_label.endswith('_occ')
            # 剥离后缀，获取纯净的基础标签名 (例如 p1_h_occ -> p1_h)
            base_label = raw_label.replace('_occ', '')
            
            # 如果是当前处理的目标(轴或孔)的点
            if base_label in config['kpts']:
                # v=1 表示遮挡，v=2 表示清晰可见
                v = 1 if is_occluded else 2
                pt_x, pt_y = shape['points'][0]
                
                kpt_dict[base_label] = (pt_x, pt_y, v)
                x_coords.append(pt_x)
                y_coords.append(pt_y)

    # 如果没有任何属于该目标的点，直接跳过该目标
    if not kpt_dict:
        return None

    # --- 2. 提取或生成矩形框 (Bounding Box) ---
    box_obj = None
    for shape in shape_data:
        if shape['label'] == config['box_label'] and shape['shape_type'] == 'rectangle':
            box_obj = shape
            break
            
    if box_obj is not None:
        pts = box_obj['points']
        xmin, xmax = min(p[0] for p in pts), max(p[0] for p in pts)
        ymin, ymax = min(p[1] for p in pts), max(p[1] for p in pts)
    else:
        # 【防呆机制】如果您忘了画外接矩形框，根据关键点自动生成一个框
        print(f"\n[提示] {filename} 缺少 '{config['box_label']}' 框，已自动依据关键点生成。")
        padding = 10
        xmin = max(0, min(x_coords) - padding)
        xmax = min(img_width, max(x_coords) + padding)
        ymin = max(0, min(y_coords) - padding)
        ymax = min(img_height, max(y_coords) + padding)

    # 写入框数据: class_id cx cy w h
    bbox = convert_bbox((img_width, img_height), (xmin, xmax, ymin, ymax))
    output_str += f"{config['class_id']} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}"

    # --- 3. 严格按顺序写入关键点数据 ---
    for kpt_name in config['kpts']:
        if kpt_name in kpt_dict:
            px, py, v = kpt_dict[kpt_name]
            # 归一化坐标
            n_px = px / img_width
            n_py = py / img_height
            output_str += f" {n_px:.6f} {n_py:.6f} {v}"
        else:
            # 缺失点用 0 0 0 填充，并在终端给您报警
            print(f"\n[警告] {filename} 丢失了关键点: {kpt_name} ！")
            output_str += " 0.000000 0.000000 0"

    return output_str


def main():
    if not os.path.exists(TXT_DIR):
        os.makedirs(TXT_DIR)

    json_files = glob.glob(os.path.join(JSON_DIR, "*.json"))
    if not json_files:
        print(f"在 {JSON_DIR} 目录下没有找到 JSON 文件！请检查路径。")
        return

    print(f"开始转换 {len(json_files)} 个标注文件...")

    for json_file in tqdm(json_files):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        img_w = data['imageWidth']
        img_h = data['imageHeight']
        shapes = data['shapes']
        filename = os.path.basename(json_file)
        
        txt_content = []

        # 处理 轴 (Peg)
        peg_line = process_object(shapes, img_w, img_h, PEG_CONFIG, filename)
        if peg_line:
            txt_content.append(peg_line)

        # 处理 孔 (Hole)
        hole_line = process_object(shapes, img_w, img_h, HOLE_CONFIG, filename)
        if hole_line:
            txt_content.append(hole_line)

        # 保存为 TXT
        if txt_content:
            txt_filename = os.path.splitext(filename)[0] + ".txt"
            with open(os.path.join(TXT_DIR, txt_filename), 'w', encoding='utf-8') as f_out:
                f_out.write('\n'.join(txt_content))

    print("\n✅ 所有文件转换完成！标签已存入: ", TXT_DIR)


if __name__ == "__main__":
    main()