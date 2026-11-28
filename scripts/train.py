#!/usr/bin/env python3
"""GitHub Actions 训练入口：YOLO26n 单类目标检测，CPU runner。

设计要点：
- time 上限由 ultralytics 的 time 参数控制（小时），到点会在 epoch 边界停下；
  runner 硬超时 350 分钟，所以 time_hours 默认 5.0 留出导出余量。
- cache=ram：472 张 1280x800 约 60MB，全塞内存，省掉每轮磁盘解码。
- 关掉 mosaic 的最后 10 轮（close_mosaic）让模型在干净图上收敛。
- 单类任务强制 single_cls，避免 nc=1 与数据集标签不匹配时的静默错位。
"""
import argparse
import os
import sys

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset/data.yaml')
    ap.add_argument('--weights', default='yolo26n.pt')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--time-hours', type=float, default=5.0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--patience', type=int, default=15)
    args = ap.parse_args()

    threads = os.cpu_count() or 4
    torch.set_num_threads(threads)
    print(f'torch {torch.__version__} threads={threads}', flush=True)

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device='cpu',
        workers=args.workers,
        time=args.time_hours,
        patience=args.patience,
        optimizer='auto',
        cos_lr=True,
        close_mosaic=10,
        cache='ram',
        single_cls=True,
        amp=False,
        plots=True,
        val=True,
        save=True,
        project='runs/detect',
        name='train',
        exist_ok=True,
        seed=0,
        deterministic=True,
        verbose=True,
    )

    best = 'runs/detect/train/weights/best.pt'
    if not os.path.exists(best):
        print(f'ERROR: {best} 不存在，训练未产出权重', file=sys.stderr)
        sys.exit(1)
    print(f'BEST_WEIGHTS {os.path.abspath(best)} size={os.path.getsize(best)}')


if __name__ == '__main__':
    main()
