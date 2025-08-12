import os

# 标签文件夹路径
label_dir = r"E:\YoloV11\ultralytics-main\ultralytics-main\test\lable"  # 改成你自己的路径

# 获取所有 txt 文件并按数字排序
labels = sorted(
    [f for f in os.listdir(label_dir) if f.lower().endswith('.txt')],
    key=lambda x: int(os.path.splitext(x)[0])
)

# 重命名 txt 文件
for idx, label_name in enumerate(labels):
    old_path = os.path.join(label_dir, label_name)
    new_path = os.path.join(label_dir, f"{idx}.txt")
    os.rename(old_path, new_path)

print("✅ 标签文件重命名完成！")
