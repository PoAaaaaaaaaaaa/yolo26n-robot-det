#!/usr/bin/env python3
"""GitHub Actions 训练入口：YOLO26n 单类目标检测，CPU runner。

关键坑：ultralytics 对相对 project 会拼到 settings 的 runs_dir 上，
在 Actions 里 runs_dir 可能指向 site-packages 下的临时目录，
产物就跑到 runs/detect/train/weights/best.pt 以外的地方。
所以 project 一律传绝对路径，并在结束后按 save_dir 回报真实位置。
"""
import argparse
import glob
import os
import shutil
import sys

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset/data.yaml')
    ap.add_argument('--weights', default='yolo26n.pt')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--time-hours', type=float, default=4.5)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--project', default='runs/detect')
    ap.add_argument('--name', default='train')
    args = ap.parse_args()

    threads = os.cpu_count() or 4
    torch.set_num_threads(threads)
    print(f'torch {torch.__version__} threads={threads}', flush=True)

    project = os.path.abspath(args.project)
    model = YOLO(args.weights)
    model.train(
        data=os.path.abspath(args.data),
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
        project=project,
        name=args.name,
        exist_ok=True,
        seed=0,
        deterministic=True,
        verbose=True,
    )

    save_dir = str(model.trainer.save_dir)
    print(f'TRAIN_SAVE_DIR {save_dir}', flush=True)

    best = os.path.join(save_dir, 'weights', 'best.pt')
    if not os.path.exists(best):
        found = glob.glob(os.path.join(save_dir, '**', 'best.pt'), recursive=True)
        if not found:
            print(f'ERROR: 找不到 best.pt，save_dir={save_dir}', file=sys.stderr)
            sys.exit(1)
        best = found[0]

    # 统一落到 runs/detect/train/weights/best.pt，后续步骤直接引用这个路径
    target_dir = os.path.join(project, args.name, 'weights')
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, 'best.pt')
    if os.path.abspath(best) != os.path.abspath(target):
        shutil.copy2(best, target)
    shutil.copy2(best, 'best.pt')  # 再放一份到仓库根，最稳的引用点

    csv_src = os.path.join(save_dir, 'results.csv')
    if os.path.exists(csv_src):
        os.makedirs(os.path.dirname(os.path.abspath(f'{project}/{args.name}/results.csv')),
                    exist_ok=True)
        shutil.copy2(csv_src, os.path.join(project, args.name, 'results.csv'))

    print(f'BEST_WEIGHTS {os.path.abspath(target)} size={os.path.getsize(target)}')


if __name__ == '__main__':
    main()
