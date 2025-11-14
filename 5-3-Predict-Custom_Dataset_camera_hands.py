import cv2
import torch
from PIL import Image
from ultralytics import YOLO
import time

# 有 GPU 就用 GPU，没有就用 CPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 载入预训练图像分类模型
model = YOLO('./checkpoint/best.pt')
model = model.to(device)

# ------ 可视化配置 ------
bbox_color = (150, 0, 0)             # 框的 BGR 颜色
bbox_thickness = 2                   # 框的线宽

# 框类别文字
bbox_labelstr = {
    'font_size':1,         # 字体大小
    'font_thickness':2,    # 字体粗细
    'offset_x':0,          # X 方向，文字偏移距离，向右为正
    'offset_y':-10,        # Y 方向，文字偏移距离，向下为正
}

#关键点绘制
kpt_color_map = {
    0: {'color': [255, 0, 0], 'radius': 5},  # 将 radius 缩小到 5
    1: {'color': [0, 255, 0], 'radius': 5},
    2: {'color': [0, 0, 255], 'radius': 5},
    3: {'color': [255, 255, 0], 'radius': 5},
    4: {'color': [0, 255, 255], 'radius': 5},
    5: {'color': [255, 0, 255], 'radius': 5},
    6: {'color': [128, 0, 128], 'radius': 5},
    7: {'color': [128, 128, 0], 'radius': 5},
    8: {'color': [0, 128, 128], 'radius': 5},
    9: {'color': [128, 128, 128], 'radius': 5},
    10: {'color': [255, 165, 0], 'radius': 5},
}

#关键点标签绘制
kpt_labelstr = {
    'font_size': 1,         # 缩小字体大小
    'font_thickness': 2,      # 减小字体粗细
    'offset_x': 5,            # 调整偏移量以适应新的圆圈大小
    'offset_y': 0,
}


skeleton_map = [
    {'srt_kpt_id': 0, 'dst_kpt_id': 1, 'color': [0, 100, 255], 'thickness': 3},
    {'srt_kpt_id': 1, 'dst_kpt_id': 2, 'color': [0, 255, 0], 'thickness': 3},
    {'srt_kpt_id': 0, 'dst_kpt_id': 3, 'color': [255, 0, 0], 'thickness': 3},
    {'srt_kpt_id': 3, 'dst_kpt_id': 4, 'color': [0, 0, 255], 'thickness': 3},
    {'srt_kpt_id': 0, 'dst_kpt_id': 5, 'color': [255, 255, 0], 'thickness': 3},
    {'srt_kpt_id': 5, 'dst_kpt_id': 6, 'color': [0, 255, 255], 'thickness': 3},
    {'srt_kpt_id': 0, 'dst_kpt_id': 7, 'color': [255, 0, 255], 'thickness': 3},
    {'srt_kpt_id': 7, 'dst_kpt_id': 8, 'color': [128, 128, 0], 'thickness': 3},
    {'srt_kpt_id': 0, 'dst_kpt_id': 9, 'color': [128, 0, 128], 'thickness': 3},
    {'srt_kpt_id': 9, 'dst_kpt_id': 10, 'color': [0, 128, 128], 'thickness': 3},
]


def process_frame(img_bgr):
    '''
    输入摄像头画面 bgr-array，输出图像 bgr-array
    '''
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    results = model(img_pil, verbose=False)

    num_bbox = len(results[0].boxes.cls)
    bboxes_xyxy = results[0].boxes.xyxy.cpu().numpy().astype('uint32')
    bboxes_keypoints = results[0].keypoints.xy.cpu().numpy().astype('uint32')

    for idx in range(num_bbox):
        bbox_xyxy = bboxes_xyxy[idx]
        bbox_label = results[0].names[0]
        img_bgr = cv2.rectangle(img_bgr, (bbox_xyxy[0], bbox_xyxy[1]), (bbox_xyxy[2], bbox_xyxy[3]), bbox_color, bbox_thickness)
        img_bgr = cv2.putText(img_bgr, bbox_label,
                              (bbox_xyxy[0] + bbox_labelstr['offset_x'], bbox_xyxy[1] + bbox_labelstr['offset_y']),
                              cv2.FONT_HERSHEY_SIMPLEX, bbox_labelstr['font_size'], bbox_color, bbox_labelstr['font_thickness'])

        bbox_keypoints = bboxes_keypoints[idx]
        if bbox_keypoints is None or len(bbox_keypoints) == 0:
            continue

        # 骨架连线
        for skeleton in skeleton_map:
            srt_kpt_id = skeleton['srt_kpt_id']
            dst_kpt_id = skeleton['dst_kpt_id']
            if srt_kpt_id < len(bbox_keypoints) and dst_kpt_id < len(bbox_keypoints):
                srt_kpt = bbox_keypoints[srt_kpt_id]
                dst_kpt = bbox_keypoints[dst_kpt_id]
                if tuple(srt_kpt) != (0, 0) and tuple(dst_kpt) != (0, 0):  # 检查坐标是否为 (0, 0)
                    img_bgr = cv2.line(img_bgr, tuple(srt_kpt), tuple(dst_kpt), color=skeleton['color'], thickness=skeleton['thickness'])

        # 关键点绘制
        for kpt_id, kpt_info in kpt_color_map.items():
            if kpt_id < len(bbox_keypoints):
                kpt = bbox_keypoints[kpt_id]
                img_bgr = cv2.circle(img_bgr, tuple(kpt), kpt_info['radius'], kpt_info['color'], -1)
                img_bgr = cv2.putText(img_bgr, str(kpt_id),
                                      (kpt[0] + kpt_labelstr['offset_x'], kpt[1] + kpt_labelstr['offset_y']),
                                      cv2.FONT_HERSHEY_SIMPLEX, kpt_labelstr['font_size'], kpt_info['color'], kpt_labelstr['font_thickness'])

    return img_bgr

# 打开摄像头
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = process_frame(frame)
    cv2.imshow('Skeleton Detection', frame)


    # 按下 'Esc' 键退出
    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()
