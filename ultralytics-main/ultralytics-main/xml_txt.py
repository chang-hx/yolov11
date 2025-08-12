import os
import xml.etree.ElementTree as ET

# 类别名列表
classes = ["友军", "人质", "敌人"]  # <-- 这里改成你自己的类别

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (x*dw, y*dh, w*dw, h*dh)

in_dir =r"E:\YoloV11\data\outputs"  # 存放xml的目录
out_dir = r"E:\YoloV11\ultralytics-main\ultralytics-main\data\txt"  # 输出txt的目录
os.makedirs(out_dir, exist_ok=True)

for file in os.listdir(in_dir):
    if not file.endswith(".xml"):
        continue
    tree = ET.parse(os.path.join(in_dir, file))
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(os.path.join(out_dir, file.replace(".xml", ".txt")), 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (
                float(xmlbox.find('xmin').text),
                float(xmlbox.find('ymin').text),
                float(xmlbox.find('xmax').text),
                float(xmlbox.find('ymax').text)
            )
            bb = convert((w, h), b)
            out_file.write(f"{cls_id} {' '.join([str(round(a, 6)) for a in bb])}\n")
