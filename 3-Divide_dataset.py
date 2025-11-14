import os
import shutil
import random
from tqdm import tqdm

# 指定根目录路径
dataset_root_target = "./datasets/divide_hands/"       # 分配目标路径 分配一个新的文件夹给新划分的数据
dataset_root_src = "./datasets/hands/"  # dataset 来源
images_src = os.path.join(dataset_root_src, "images")
labels_src = os.path.join(dataset_root_src, "yolo")  # 需要txt文件格式
# print(os.listdir(img_src))


# Target：创建 images 以及底下的 train, val 文件夹
target_images = os.path.join(dataset_root_target, "images")
target_images_train = os.path.join(target_images, "train")
target_images_val = os.path.join(target_images, "val")
os.makedirs(target_images, exist_ok=True)
os.makedirs(target_images_train, exist_ok=True)
os.makedirs(target_images_val, exist_ok=True)

# Target：创建 labels 以及底下的 train, val 文件夹
target_labels = os.path.join(dataset_root_target, "labels")
target_labels_train = os.path.join(target_labels, "train")
target_labels_val = os.path.join(target_labels, "val")
os.makedirs(target_labels, exist_ok=True)
os.makedirs(target_labels_train, exist_ok=True)
os.makedirs(target_labels_val, exist_ok=True)

test_frac = 0.2  # 测试集比例
random.seed(123) # 随机数种子，便于复现
img_paths = os.listdir(images_src)
# print(img_paths)
random.shuffle(img_paths) # 随机打乱
# print(img_paths)


# 产生训练集和测试集文件名列表
val_number = int(len(img_paths) * test_frac) # 测试集文件个数
train_files = img_paths[val_number:]         # 训练集文件名列表
val_files = img_paths[:val_number]           # 测试集文件名列表

print('数据集文件总数', len(img_paths))
print('训练集文件个数', len(train_files))
print('测试集文件个数', len(val_files))
# print(img_paths)

# 处理训练集图片和标注档案
for each in tqdm(train_files):
    shutil.copy2(os.path.join(images_src, each), target_images_train)
    json_file = each.split('.')[0] + '.txt'
    # print(json_file)
    shutil.copy2(os.path.join(labels_src, json_file), target_labels_train)

# 处理验证集图片和标注档案
for each in tqdm(val_files):
    # shutil.move(os.path.join(img_src, each), target_images_train)
    shutil.copy2(os.path.join(images_src, each), target_images_val)
    json_file = each.split('.')[0] + '.txt'
    shutil.copy2(os.path.join(labels_src, json_file), target_labels_val)
