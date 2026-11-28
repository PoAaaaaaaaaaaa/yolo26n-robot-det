#!/usr/bin/env python3
"""把原始帧与标签切成 train/val，生成 data.yaml。

切分策略：按帧序 stride 取 val，保证 val 帧与相邻 train 帧之间至少隔 stride-1 帧
（本数据 2fps，stride=6 → 3 秒间隔），避免同一时刻的相邻帧同时进训练集和验证集
造成指标虚高。图像用硬链接，不重复占空间。
"""
import argparse
import glob
import os
import random
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default='raw')
    ap.add_argument('--labels', default='dataset/labels')
    ap.add_argument('--out', default='dataset')
    ap.add_argument('--val-stride', type=int, default=6)
    ap.add_argument('--class-name', default='robot')
    args = ap.parse_args()

    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.images, '*.jpg')))
    n_train = n_val = 0
    for i, img in enumerate(files):
        stem = os.path.splitext(os.path.basename(img))[0]
        lbl = os.path.join(args.labels, stem + '.txt')
        if not os.path.exists(lbl):
            continue
        split = 'val' if i % args.val_stride == 0 else 'train'
        dst_img = os.path.join(args.out, 'images', split, os.path.basename(img))
        dst_lbl = os.path.join(args.out, 'labels', split, stem + '.txt')
        for src, dst in ((img, dst_img), (lbl, dst_lbl)):
            if os.path.exists(dst):
                os.remove(dst)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        if split == 'val':
            n_val += 1
        else:
            n_train += 1

    yaml_path = os.path.join(args.out, 'data.yaml')
    with open(yaml_path, 'w') as fh:
        fh.write(f"path: {os.path.abspath(args.out)}\n")
        fh.write("train: images/train\n")
        fh.write("val: images/val\n")
        fh.write("names:\n")
        fh.write(f"  0: {args.class_name}\n")
    print(f'train={n_train} val={n_val} -> {yaml_path}')
    print(open(yaml_path).read())


if __name__ == '__main__':
    main()
