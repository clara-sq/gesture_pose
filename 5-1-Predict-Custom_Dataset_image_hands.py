import cv2
import torch
from matplotlib import pyplot as plt
from ultralytics import YOLO

# 模型
model = YOLO('./checkpoint/best3.pt')

# 输入图像
# img_path = './images/'
img_path = './images/P1080698.jpg'

# 推理预测
results = model(img_path, save=True)
# print(f"The length of results is {len(results)}")
# print(results[0])


# ------ OpenCV可视化 ------
# 框（rectangle）：颜色、线宽
bbox_color = (150, 0, 0)  # 框的 BGR 颜色
bbox_thickness = 6  # 框的线宽

# 框类别文字
bbox_labelstr = {
    'font_size': 4,  # 字体大小
    'font_thickness': 10,  # 字体粗细
    'offset_x': 0,  # X 方向，文字偏移距离，向右为正
    'offset_y': -80,  # Y 方向，文字偏移距离，向下为正
}

# 关键点配色
kpt_color_map = {
    'point0': {'id': 0, 'color': [255, 0, 0], 'radius': 30, 'thickness': -1},  # 红色
    'point1': {'id': 1, 'color': [0, 255, 0], 'radius': 30, 'thickness': -1},  # 绿色
    'point2': {'id': 2, 'color': [0, 0, 255], 'radius': 30, 'thickness': -1},  # 蓝色
    'point3': {'id': 3, 'color': [255, 255, 0], 'radius': 30, 'thickness': -1},  # 黄色
    'point4': {'id': 4, 'color': [0, 255, 255], 'radius': 30, 'thickness': -1},  # 青色
    'point5': {'id': 5, 'color': [255, 0, 255], 'radius': 30, 'thickness': -1},  # 品红色
    'point6': {'id': 6, 'color': [128, 0, 128], 'radius': 30, 'thickness': -1},  # 紫色
    'point7': {'id': 7, 'color': [128, 128, 0], 'radius': 30, 'thickness': -1},  # 橄榄绿
    'point8': {'id': 8, 'color': [0, 128, 128], 'radius': 30, 'thickness': -1},  # 深青色
    'point9': {'id': 9, 'color': [128, 128, 128], 'radius': 30, 'thickness': -1},  # 灰色
    'point10': {'id': 10, 'color': [255, 165, 0], 'radius': 30, 'thickness': -1}  # 橙色
}

# 关键点类别文字
kpt_labelstr = {
    'font_size': 4,  # 字体大小
    'font_thickness': 10,  # 字体粗细
    'offset_x': 30,  # X 方向，文字偏移距离，向右为正
    'offset_y': 120,  # Y 方向，文字偏移距离，向下为正
}

# 骨架连接 BGR 配色
skeleton_map = [
    {'srt_kpt_id': 0, 'dst_kpt_id': 1, 'color': [0, 100, 255], 'thickness': 5},
    {'srt_kpt_id': 1, 'dst_kpt_id': 2, 'color': [0, 255, 0], 'thickness': 5},
    {'srt_kpt_id': 0, 'dst_kpt_id': 3, 'color': [255, 0, 0], 'thickness': 5},
    {'srt_kpt_id': 3, 'dst_kpt_id': 4, 'color': [0, 0, 255], 'thickness': 5},
    {'srt_kpt_id': 0, 'dst_kpt_id': 5, 'color': [255, 255, 0], 'thickness': 5},
    {'srt_kpt_id': 5, 'dst_kpt_id': 6, 'color': [0, 255, 255], 'thickness': 5},
    {'srt_kpt_id': 0, 'dst_kpt_id': 7, 'color': [255, 0, 255], 'thickness': 5},
    {'srt_kpt_id': 7, 'dst_kpt_id': 8, 'color': [128, 128, 0], 'thickness': 5},
    {'srt_kpt_id': 0, 'dst_kpt_id': 9, 'color': [128, 0, 128], 'thickness': 5},
    {'srt_kpt_id': 9, 'dst_kpt_id': 10, 'color': [0, 128, 128], 'thickness': 5}
]

# ------ 载入图像 ------
img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# ------ 目标检测框与关键点 ------
num_bbox = len(results[0].boxes.cls)
bboxes_xyxy = results[0].boxes.xyxy.cpu().numpy().astype('uint32')
bboxes_keypoints = results[0].keypoints.xy.cpu().numpy().astype('uint32')

# ------ 遍历每个框，画框与关键点 ------
for idx in range(num_bbox):
    bbox_xyxy = bboxes_xyxy[idx]
    bbox_label = results[0].names[0]

    # 画框
    img_bgr = cv2.rectangle(img_bgr, (bbox_xyxy[0], bbox_xyxy[1]), (bbox_xyxy[2], bbox_xyxy[3]), bbox_color, bbox_thickness)

    # 写框类别文字
    img_bgr = cv2.putText(img_bgr, bbox_label,
                          (bbox_xyxy[0] + bbox_labelstr['offset_x'], bbox_xyxy[1] + bbox_labelstr['offset_y']),
                          cv2.FONT_HERSHEY_SIMPLEX, bbox_labelstr['font_size'], bbox_color,
                          bbox_labelstr['font_thickness'])

    bbox_keypoints = bboxes_keypoints[idx]  # 获取该框的关键点

    # 画骨架连接
    for skeleton in skeleton_map:
        srt_kpt_id = skeleton['srt_kpt_id']
        dst_kpt_id = skeleton['dst_kpt_id']

        srt_kpt_x = bbox_keypoints[srt_kpt_id][0]
        srt_kpt_y = bbox_keypoints[srt_kpt_id][1]
        dst_kpt_x = bbox_keypoints[dst_kpt_id][0]
        dst_kpt_y = bbox_keypoints[dst_kpt_id][1]

        skeleton_color = skeleton['color']
        skeleton_thickness = skeleton['thickness']

        img_bgr = cv2.line(img_bgr, (srt_kpt_x, srt_kpt_y), (dst_kpt_x, dst_kpt_y), color=skeleton_color, thickness=skeleton_thickness)

    # 画关键点
    for kpt_id in kpt_color_map:
        kpt_idx = kpt_color_map[kpt_id]['id']  # 获取对应关键点的 id
        kpt_color = kpt_color_map[kpt_id]['color']
        kpt_radius = kpt_color_map[kpt_id]['radius']
        kpt_x = bbox_keypoints[kpt_idx][0]
        kpt_y = bbox_keypoints[kpt_idx][1]

        img_bgr = cv2.circle(img_bgr, (kpt_x, kpt_y), kpt_radius, kpt_color, -1)

        kpt_label = str(kpt_id)  # 关键点类别 ID
        img_bgr = cv2.putText(img_bgr, kpt_label,
                              (kpt_x + kpt_labelstr['offset_x'], kpt_y + kpt_labelstr['offset_y']),
                              cv2.FONT_HERSHEY_SIMPLEX, kpt_labelstr['font_size'], kpt_color,
                              kpt_labelstr['font_thickness'])

# 显示结果
plt.imshow(img_bgr[:, :, ::-1])
plt.show()

cv2.imwrite('outputs/7-1-3-output.jpg', img_bgr)
