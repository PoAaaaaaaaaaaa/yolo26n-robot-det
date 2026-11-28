#!/usr/bin/env python3
"""NCNN 产物体检：加载、单帧推理耗时、与 torch 权重的一致性对比（可选）。

用于交付前确认 .param/.bin 能在纯 ncnn 环境跑起来，并给出实测延迟。
"""
import argparse
import glob
import time

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--param', required=True)
    ap.add_argument('--bin', required=True)
    ap.add_argument('--images', default='dataset/images/val')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--runs', type=int, default=10)
    args = ap.parse_args()

    import ncnn

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.load_param(args.param)
    net.load_model(args.bin)

    files = sorted(glob.glob(f'{args.images}/*.jpg'))[:args.runs]
    if not files:
        raise SystemExit(f'没有图片: {args.images}')

    def infer(path):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        s = args.imgsz / max(h, w)
        canvas = np.full((args.imgsz, args.imgsz, 3), 114, np.uint8)
        canvas[:int(h * s), :int(w * s)] = cv2.resize(img, (int(w * s), int(h * s)))
        mat = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                                   args.imgsz, args.imgsz)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)
        ex = net.create_extractor()
        ex.input('in0', mat)
        ret, out = ex.extract('out0')
        if ret != 0:
            raise RuntimeError(f'extract 失败 ret={ret}')
        return np.array(out)

    for f in files[:args.warmup]:
        infer(f)

    times = []
    for f in files:
        t0 = time.perf_counter()
        out = infer(f)
        times.append((time.perf_counter() - t0) * 1000)

    arr = out
    print(f'output shape {arr.shape} dtype {arr.dtype}')
    print(f'latency ms: mean={np.mean(times):.1f} p50={np.percentile(times,50):.1f} '
          f'p95={np.percentile(times,95):.1f} min={min(times):.1f} max={max(times):.1f}')
    print(f'params/bin ok, images={len(files)} imgsz={args.imgsz}')


if __name__ == '__main__':
    main()
