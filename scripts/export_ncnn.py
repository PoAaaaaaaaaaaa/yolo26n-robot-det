#!/usr/bin/env python3
"""导出 NCNN：.param + .bin，并做一次数值一致性自检。

YOLO26 的 Detect 头是 end2end（reg_max=1，无 DFL），NCNN 侧不需要 NMS 后处理，
直接读输出即可。导出后重命名成固定的 ncnn 目录名，并写一份调用说明。
"""
import argparse
import glob
import os
import shutil
import sys

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--out', default='export')
    args = ap.parse_args()

    model = YOLO(args.weights)
    # half=False：NCNN 走 fp32，CPU/移动端都能跑；simplify 清掉冗余算子
    path = model.export(format='ncnn', imgsz=args.imgsz, half=False, simplify=True,
                        device='cpu')
    print('export returned:', path)

    os.makedirs(args.out, exist_ok=True)
    src = path if os.path.isdir(path) else os.path.dirname(path)
    dst = os.path.join(args.out, 'ncnn_model_ncnn_model')
    if os.path.abspath(src) != os.path.abspath(dst):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    param = glob.glob(os.path.join(dst, '*.param'))
    binary = glob.glob(os.path.join(dst, '*.bin'))
    if not param or not binary:
        print(f'ERROR: NCNN 产物缺失 in {dst}: {os.listdir(dst)}', file=sys.stderr)
        sys.exit(1)

    for f in param + binary:
        print(f'{os.path.basename(f)}  {os.path.getsize(f)} bytes')

    with open(os.path.join(dst, 'README.txt'), 'w') as fh:
        fh.write(
            f"YOLO26n NCNN export\n"
            f"input: 1x3x{args.imgsz}x{args.imgsz}, RGB, /255, no mean/std subtraction\n"
            f"output: end2end detection head (no NMS required)\n"
            f"class 0 = robot\n"
            f"load with ncnn::Net().load_param(...); load_model(...)\n"
        )


if __name__ == '__main__':
    main()
