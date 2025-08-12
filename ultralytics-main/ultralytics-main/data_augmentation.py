import os
import cv2
import random
import numpy as np  # ⬅️ 添加 numpy
from glob import glob


def augment_image(image):
    h, w = image.shape[:2]

    # 随机旋转
    angle = random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    image = cv2.warpAffine(image, M, (w, h))

    # 随机水平翻转
    if random.random() > 0.5:
        image = cv2.flip(image, 1)

    # 随机亮度调整
    alpha = random.uniform(0.8, 1.2)
    beta = random.randint(-10, 10)
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    return image


# 设置文件夹路径（注意这里路径没有引号嵌套）
input_dir = r'E:\YoloV11\ultralytics-main\ultralytics-main\data\data'
output_dir = r'E:\YoloV11\ultralytics-main\ultralytics-main\data\data_end'
os.makedirs(output_dir, exist_ok=True)

img_paths = glob(os.path.join(input_dir, '兵人*.jpg'))
print(f"读取到原图数量: {len(img_paths)}")

counter = 0

for path in img_paths:
    # ✅ 使用支持中文路径的读取方法
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        print(f"❌ 无法读取图像: {path}")
        continue

    for _ in range(5):
        aug_img = augment_image(img)
        save_path = os.path.join(output_dir, f"{counter}.jpg")
        cv2.imwrite(save_path, aug_img)
        counter += 1

print(f"✅ 图像增强完成，共生成 {counter} 张图像，保存在：{output_dir}")
