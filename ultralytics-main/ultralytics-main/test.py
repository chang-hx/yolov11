# -*- coding: utf-8 -*-
import os
from ultralytics import YOLO
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# 加载模型
MODEL_PATH = r'E:\YoloV11\ultralytics-main\ultralytics-main\runs\train\exp13\weights\last.pt'
model = YOLO(MODEL_PATH)

# 获取模型原始类别名，并将 class 2 "伤员" 替换为显示名 "人质"
if hasattr(model, "names") and isinstance(model.names, dict) and model.names:
    CLASS_NAMES = model.names.copy()  # 防止修改原始模型属性
    if 2 in CLASS_NAMES:
        #print(f"将类别 '{CLASS_NAMES[2]}' (class 2) 显示为 '人质'")
        CLASS_NAMES[2] = "人质"
    else:
        # 如果没有 class 2，提供默认映射
        CLASS_NAMES = {0: "敌军", 1: "友军", 2: "人质"}
else:
    # 如果模型没有 names 属性，则手动定义
    CLASS_NAMES = {0: "敌军", 1: "友军", 2: "人质"}

# 路径配置
TEST_IMAGE_DIR = r'E:\YoloV11\ultralytics-main\ultralytics-main\data\bingren\test\images'
SAVE_DIR = r"E:\YoloV11\ultralytics-main\ultralytics-main\result\bingren"
os.makedirs(SAVE_DIR, exist_ok=True)

# 中文字体路径（请确保字体文件存在）
FONT_PATH = "C:/Windows/Fonts/simhei.ttf"  # 黑体，支持中文
FONT_SIZE = 20
try:
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
except IOError:
    print(f"警告：字体文件 '{FONT_PATH}' 未找到，使用默认字体代替。")
    font = ImageFont.load_default()

# 打印最终使用的类别字典（调试用）
#print("最终类别字典（用于显示）：", CLASS_NAMES)

# 遍历测试图像
image_files = [f for f in os.listdir(TEST_IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
image_files.sort()  # 按文件名排序，便于查看

for image_name in image_files:
    image_path = os.path.join(TEST_IMAGE_DIR, image_name)
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像：{image_path}")
        continue

    # 使用模型推理（关闭详细输出）
    results = model(image_path, verbose=False)[0]

    # 初始化各类别计数
    counts = {name: 0 for name in CLASS_NAMES.values()}

    # 转为 PIL 图像以支持中文绘制
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(image_pil)

    # 遍历检测框
    for box in results.boxes:
        cls_id = int(box.cls.cpu().numpy()[0])
        confidence = float(box.conf.cpu().numpy()[0])
        label = CLASS_NAMES.get(cls_id, "未知")

        # 更新计数
        if label in counts:
            counts[label] += 1

        # 获取边界框坐标
        xyxy = box.xyxy.cpu().numpy()[0].astype(int)
        x1, y1, x2, y2 = xyxy

        # 绘制中文标签（在框上方）
        text = f"{label} {confidence:.2f}"
        text_x = x1
        text_y = max(0, y1 - FONT_SIZE - 5)

        try:
            draw.text((text_x, text_y), text, font=font, fill=(255, 0, 0))  # 红色文字
        except:
            # 如果字体绘制失败，跳过文字（或可用 cv2 添加英文）
            pass

    # 将 PIL 图像转回 OpenCV 格式
    image_result = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    # 使用 OpenCV 绘制绿色边界框
    for box in results.boxes:
        xyxy = box.xyxy.cpu().numpy()[0].astype(int)
        cv2.rectangle(image_result, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)

    # 保存结果图像
    save_path = os.path.join(SAVE_DIR, image_name)
    cv2.imwrite(save_path, image_result)
    #print(f"已保存结果：{save_path}")

    # 输出检测统计（使用新名称）
    result_str = f"{image_name} 中检测结果："
    result_str += "  ".join([f"{cls}：{cnt} 人" for cls, cnt in counts.items()])
    print(result_str)

print("✅ 所有图像处理完成！")