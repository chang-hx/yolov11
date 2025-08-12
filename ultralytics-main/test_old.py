# -*- coding: utf-8 -*-
import os
from ultralytics import YOLO
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# 加载模型
MODEL_PATH = r'E:\YoloV11\ultralytics-main\ultralytics-main\runs\train\exp13\weights\last.pt'
model = YOLO(MODEL_PATH)

# 自动获取类别名（如模型里没有，则手动设置）
if hasattr(model, "names") and isinstance(model.names, dict) and model.names:
    CLASS_NAMES = model.names
else:
    CLASS_NAMES = {0: "靶"}

# 路径配置
TEST_IMAGE_DIR = r'E:\YoloV11\ultralytics-main\ultralytics-main\data\bingren\test\images'
SAVE_DIR = r"E:\YoloV11\ultralytics-main\ultralytics-main\result\bingren"
os.makedirs(SAVE_DIR, exist_ok=True)

# 中文字体路径（请确认该路径字体文件存在）
FONT_PATH = "C:/Windows/Fonts/simhei.ttf"
FONT_SIZE = 20
font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

# 只打印一次类别字典（调试用，可以删掉）
print("类别字典：", CLASS_NAMES)

# 遍历测试图像
image_files = [f for f in os.listdir(TEST_IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for image_name in image_files:
    image_path = os.path.join(TEST_IMAGE_DIR, image_name)
    image = cv2.imread(image_path)

    # 关闭模型默认推理打印，获取结果
    results = model(image_path, verbose=False)[0]

    counts = {name: 0 for name in CLASS_NAMES.values()}

    # 转成 PIL Image，绘制中文标签文字
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_pil)

    for box in results.boxes:
        cls_id = int(box.cls.cpu().numpy()[0])
        label = CLASS_NAMES.get(cls_id, "未知")
        counts[label] = counts.get(label, 0) + 1

        xyxy = box.xyxy.cpu().numpy()[0].astype(int)
        conf = float(box.conf.cpu().numpy()[0])

        text = f'{label} {conf:.2f}'
        text_x, text_y = xyxy[0], max(0, xyxy[1] - FONT_SIZE - 5)
        draw.text((text_x, text_y), text, font=font, fill=(255, 0, 0))

    # PIL转回OpenCV格式
    image = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    # 用OpenCV绘制检测框
    for box in results.boxes:
        xyxy = box.xyxy.cpu().numpy()[0].astype(int)
        cv2.rectangle(image, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)

    # 保存图片
    save_path = os.path.join(SAVE_DIR, image_name)
    cv2.imwrite(save_path, image)

    # 简洁输出检测结果
    output = f"{image_name} 中检测结果："
    output += "  ".join([f"{k}：{v} 人" for k, v in counts.items()])
    print(output)
