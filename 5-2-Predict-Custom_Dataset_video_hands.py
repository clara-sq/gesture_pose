import os
import cv2
import shutil
import stat
import time

import torch
import mmcv
from PIL import Image

from ultralytics import YOLO
from mmengine import ProgressBar


# 有 GPU 就用 GPU，没有就用 CPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 载入预训练关键点检测模型
model = YOLO('./checkpoint/best.pt')
model = model.to(device)

# ------ 可视化配置 ------
bbox_color = (150, 0, 0)             # 框的 BGR 颜色
bbox_thickness = 2                   # 框的线宽

bbox_labelstr = {
    'font_size': 1,         # 字体大小
    'font_thickness': 2,    # 字体粗细
    'offset_x': 0,          # X 方向，文字偏移距离，向右为正
    'offset_y': -10,        # Y 方向，文字偏移距离，向下为正
}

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

kpt_labelstr = {
    'font_size': 1.5,             # 字体大小
    'font_thickness': 2,       # 字体粗细
    'offset_x': 10,             # X 方向，文字偏移距离，向右为正
    'offset_y': 0,            # Y 方向，文字偏移距离，向下为正
}

skeleton_map = [
    {'srt_kpt_id': 0, 'dst_kpt_id': 1, 'color': [0, 100, 255], 'thickness': 2},
    {'srt_kpt_id': 1, 'dst_kpt_id': 2, 'color': [0, 255, 0], 'thickness': 2},
    {'srt_kpt_id': 0, 'dst_kpt_id': 3, 'color': [255, 0, 0], 'thickness': 2},
    {'srt_kpt_id': 3, 'dst_kpt_id': 4, 'color': [0, 0, 255], 'thickness': 2},
    {'srt_kpt_id': 0, 'dst_kpt_id': 5, 'color': [255, 255, 0], 'thickness': 2},
    {'srt_kpt_id': 5, 'dst_kpt_id': 6, 'color': [0, 255, 255], 'thickness': 2},
    {'srt_kpt_id': 0, 'dst_kpt_id': 7, 'color': [255, 0, 255], 'thickness': 2},
    {'srt_kpt_id': 7, 'dst_kpt_id': 8, 'color': [128, 128, 0], 'thickness': 2},
    {'srt_kpt_id': 0, 'dst_kpt_id': 9, 'color': [128, 0, 128], 'thickness': 2},
    {'srt_kpt_id': 9, 'dst_kpt_id': 10, 'color': [0, 128, 128], 'thickness': 2},
]

def process_frame(img_bgr):
    '''
    输入画面 bgr-array，输出图像 bgr-array
    '''
    # 获取视频的宽高
    h, w, _ = img_bgr.shape

    # 推理预测
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # BGR 转 RGB
    img_pil = Image.fromarray(img_rgb)  # array 转 pil
    results = model(img_pil, verbose=False)

    num_bbox = len(results[0].boxes.cls)    # 目标检测框数量
    bboxes_xyxy = results[0].boxes.xyxy.cpu().numpy().astype('uint32')  # 转成整数的 numpy array
    bboxes_keypoints = results[0].keypoints.xy.cpu().numpy().astype('uint32')  # 将关键点转为 numpy array

    # ------ 遍历每个框，划框与关键点 ------
    for idx in range(num_bbox):  # 遍历每个框
        # 获取该框坐标
        bbox_xyxy = bboxes_xyxy[idx]
        # 获取框的预测类别（对于关键点检测，只有一个类别）
        bbox_label = results[0].names[0]
        # 画框
        img_bgr = cv2.rectangle(img_bgr, (bbox_xyxy[0], bbox_xyxy[1]), (bbox_xyxy[2], bbox_xyxy[3]), bbox_color,
                                bbox_thickness)

        # 写框类别文字：图片，文字字符串，文字左上角坐标，字体，字体大小，颜色，字体粗细
        img_bgr = cv2.putText(img_bgr, bbox_label,
                              (bbox_xyxy[0] + bbox_labelstr['offset_x'], bbox_xyxy[1] + bbox_labelstr['offset_y']),
                              cv2.FONT_HERSHEY_SIMPLEX, bbox_labelstr['font_size'], bbox_color,
                              bbox_labelstr['font_thickness'])

        # 获取框的所有关键点坐标
        bbox_keypoints = bboxes_keypoints[idx]  # 该框所有关键点坐标和置信度

        # 画该框的骨架连接
        for skeleton in skeleton_map:
            srt_kpt_id = skeleton['srt_kpt_id']
            dst_kpt_id = skeleton['dst_kpt_id']
            # 获取关键点坐标
            srt_kpt = bbox_keypoints[srt_kpt_id]
            dst_kpt = bbox_keypoints[dst_kpt_id]

            # 如果关键点的坐标合法，就画线
            if srt_kpt[0] > 0 and srt_kpt[1] > 0 and dst_kpt[0] > 0 and dst_kpt[1] > 0:
                img_bgr = cv2.line(img_bgr, (srt_kpt[0], srt_kpt[1]), (dst_kpt[0], dst_kpt[1]),
                                   color=skeleton['color'], thickness=skeleton['thickness'])

        # 画该框的关键点
        for kpt_id in kpt_color_map:
            kpt_color = kpt_color_map[kpt_id]['color']
            kpt_radius = kpt_color_map[kpt_id]['radius']
            kpt_x = bbox_keypoints[kpt_id][0]
            kpt_y = bbox_keypoints[kpt_id][1]

            # 画圆：图片、XY坐标、半径、颜色、线宽（-1为填充）
            img_bgr = cv2.circle(img_bgr, (kpt_x, kpt_y), kpt_radius, kpt_color, -1)

            # 写关键点类别文字
            kpt_label = str(kpt_id)
            img_bgr = cv2.putText(img_bgr, kpt_label,
                                  (kpt_x + kpt_labelstr['offset_x'], kpt_y + kpt_labelstr['offset_y']),
                                  cv2.FONT_HERSHEY_SIMPLEX, kpt_labelstr['font_size'], kpt_color,
                                  kpt_labelstr['font_thickness'])

    return img_bgr


# 创建临时文件夹，存放每帧结果
temp_out_dir = time.strftime('%Y%m%d%H%M%S')
os.mkdir(temp_out_dir)

input_video = 'videos/hand.mp4'  # 输入视频路径
imgs_bgr = mmcv.VideoReader(input_video)

prog_bar = ProgressBar(len(imgs_bgr))      # Progress Bar

for frame_id, img_bgr in enumerate(imgs_bgr):
    img_bgr = process_frame(img_bgr)
    cv2.imwrite(f'{temp_out_dir}/{frame_id:06d}.jpg', img_bgr)
    prog_bar.update()

# 把每一帧串成视频文件
mmcv.frames2video(temp_out_dir, 'outputs/7-2-hands-output.mp4', fps=imgs_bgr.fps, fourcc='mp4v')

# 删除存放每帧画面的临时文件夹
def remove_readonly(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)

shutil.rmtree(temp_out_dir, onerror=remove_readonly)
print('删除临时文件夹', temp_out_dir)
