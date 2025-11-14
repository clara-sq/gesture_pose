import cv2
import numpy as np
import json

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


# 载入图像
img_path = "images/P1080880.JPG"
img_bgr = cv2.imread(img_path)
# plt.imshow(img_bgr[:,:,::-1])
# plt.show()

# 载入labelme格式的json标注文件
labelme_path = "images/P1080880.json"
with open(labelme_path, 'r', encoding='utf-8') as f:
    labelme = json.load(f)

# 查看标注信息
print(labelme.keys())
print(labelme['shapes'])


# 框（rectangle）可视化配置
bbox_color = (255, 129, 0)           # 框的颜色
bbox_thickness = 5                   # 框的线宽

# 框类别文字
bbox_labelstr = {
    'font_size':6,         # 字体大小
    'font_thickness':14,   # 字体粗细
    'offset_x':0,          # X 方向，文字偏移距离，向右为正
    'offset_y':-80,       # Y 方向，文字偏移距离，向下为正
}



# 关键点配色
kpt_color_map = {
    'point0': {'id': 0, 'color': [255, 0, 0], 'radius': 30, 'thickness': -1},      # 红色
    'point1': {'id': 1, 'color': [0, 255, 0], 'radius': 30, 'thickness': -1},      # 绿色
    'point2': {'id': 2, 'color': [0, 0, 255], 'radius': 30, 'thickness': -1},      # 蓝色
    'point3': {'id': 3, 'color': [255, 255, 0], 'radius': 30, 'thickness': -1},    # 黄色
    'point4': {'id': 4, 'color': [0, 255, 255], 'radius': 30, 'thickness': -1},    # 青色
    'point5': {'id': 5, 'color': [255, 0, 255], 'radius': 30, 'thickness': -1},    # 品红色
    'point6': {'id': 6, 'color': [128, 0, 128], 'radius': 30, 'thickness': -1},    # 紫色
    'point7': {'id': 7, 'color': [128, 128, 0], 'radius': 30, 'thickness': -1},    # 橄榄绿
    'point8': {'id': 8, 'color': [0, 128, 128], 'radius': 30, 'thickness': -1},    # 深青色
    'point9': {'id': 9, 'color': [128, 128, 128], 'radius': 30, 'thickness': -1},  # 灰色
    'point10': {'id': 10, 'color': [255, 165, 0], 'radius': 30, 'thickness': -1}   # 橙色
}


# 点类别文字
kpt_labelstr = {
    'font_size':4,             # 字体大小
    'font_thickness':12,       # 字体粗细
    'offset_x':30,             # X 方向，文字偏移距离，向右为正
    'offset_y':100,            # Y 方向，文字偏移距离，向下为正
}

#增加骨架连接配色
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


# 存储所有关键点的坐标（字典形式：key为关键点的ID或label，value为坐标）
keypoints = {}

# 遍历每一个标注并处理
for each_ann in labelme['shapes']:
    shape_type = each_ann['shape_type']  # 标注类型
    label = each_ann['label']           # 类别标签
    points = each_ann['points']         # 点信息

    if shape_type == 'rectangle':  # 画矩形框
        # 获取左上角和右下角坐标
        top_left_x = int(min(points[0][0], points[1][0]))
        top_left_y = int(min(points[0][1], points[1][1]))
        bottom_right_x = int(max(points[0][0], points[1][0]))
        bottom_right_y = int(max(points[0][1], points[1][1]))

        # 绘制矩形框
        img_bgr = cv2.rectangle(img_bgr, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y),
                                bbox_color, bbox_thickness)

        # 绘制框标签文字
        img_bgr = cv2.putText(img_bgr, label,
                              (top_left_x + bbox_labelstr['offset_x'], top_left_y + bbox_labelstr['offset_y']),
                              cv2.FONT_HERSHEY_SIMPLEX, bbox_labelstr['font_size'], bbox_color,
                              bbox_labelstr['font_thickness'])

    elif shape_type == 'point':  # 画关键点
        # 获取点的坐标
        x, y = int(points[0][0]), int(points[0][1])

        # 获取点的配色配置
        color = kpt_color_map[label]['color']
        radius = kpt_color_map[label]['radius']
        thickness = kpt_color_map[label]['thickness']

        # 绘制点
        img_bgr = cv2.circle(img_bgr, (x, y), radius, color, thickness)

        # 绘制点标签文字
        img_bgr = cv2.putText(img_bgr, label,
                              (x + kpt_labelstr['offset_x'], y + kpt_labelstr['offset_y']),
                              cv2.FONT_HERSHEY_SIMPLEX, kpt_labelstr['font_size'], color,
                              kpt_labelstr['font_thickness'])

        # 存储关键点的坐标到 keypoints，使用 label 或 kpt_color_map[label]['id'] 作为键
        keypoints[kpt_color_map[label]['id']] = (x, y)

# 遍历骨架连接配置信息，绘制连接线
for skeleton in skeleton_map:
    srt_kpt_id = skeleton['srt_kpt_id']  # 起点关键点ID
    dst_kpt_id = skeleton['dst_kpt_id']  # 终点关键点ID
    skeleton_color = skeleton['color']  # 骨架线颜色
    skeleton_thickness = skeleton['thickness']  # 骨架线宽

    # 检查关键点是否存在，避免错误
    if srt_kpt_id in keypoints and dst_kpt_id in keypoints:
        # 获取起点和终点的坐标
        srt_x, srt_y = keypoints[srt_kpt_id]
        dst_x, dst_y = keypoints[dst_kpt_id]

        # 绘制骨架连接
        img_bgr = cv2.line(img_bgr, (srt_x, srt_y), (dst_x, dst_y), skeleton_color, skeleton_thickness)

# 可视化结果
plt.imshow(img_bgr[:, :, ::-1])
plt.show()


