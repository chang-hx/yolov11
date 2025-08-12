# -*- coding: utf-8 -*-
import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    config = {
        "model_weights": r'E:\YoloV11\ultralytics-main\ultralytics-main\checkpoints\yolo11s.pt',  # ✅ 预训练权重
        "data": r'E:\YoloV11\ultralytics-main\ultralytics-main\data.yaml',
        "epochs": 400,
        "batch": 4,
        "imgsz": 640,
        "device": '0',  # 使用GPU 0，如用CPU则设为 ''
        "optimizer": 'SGD',
        "workers": 0,
        "close_mosaic": 10,
        "resume": False,
        "name": 'exp',
        "project": 'runs/train',
        "seed": 42,
        "save_period": 50  # ✅ 每 50 次保存一次模型
    }

    seed_everything(config["seed"])

    # ✅ 加载预训练模型
    model = YOLO(config["model_weights"])

    # ✅ 存储 loss
    loss_list = []
    log_path = os.path.join(config["project"], config["name"], 'loss_log.txt')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # ✅ 启动训练
    results = model.train(
        data=config["data"],
        imgsz=config["imgsz"],
        epochs=config["epochs"],
        batch=config["batch"],
        workers=config["workers"],
        device=config["device"],
        optimizer=config["optimizer"],
        close_mosaic=config["close_mosaic"],
        resume=config["resume"],
        project=config["project"],
        name=config["name"],
        single_cls=False,
        cache=False,
        verbose=True,
        save_period=config["save_period"]
    )

    # ✅ 提取每轮 loss 并打印
    if results and hasattr(results, 'metrics'):
        for i, epoch_result in enumerate(results.metrics):
            if 'box_loss' in epoch_result:
                total_loss = (
                    epoch_result['box_loss']
                    + epoch_result['cls_loss']
                    + epoch_result.get('dfl_loss', 0)
                )
                loss_list.append(total_loss)
                print(f"Epoch {i + 1}: Loss = {total_loss:.6f}")

    # ✅ 保存 loss 到 txt 文件
    with open(log_path, 'w') as f:
        for i, l in enumerate(loss_list):
            f.write(f"Epoch {i+1}: {l:.6f}\n")

    # ✅ 绘制 loss 曲线
    if loss_list:
        plt.figure()
        plt.plot(range(1, len(loss_list) + 1), loss_list, label="Loss", color='blue')
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("YOLOv11 Training Loss Curve")
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(config["project"], config["name"], "loss.png"))
        plt.close()


if __name__ == '__main__':
    main()
