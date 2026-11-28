#!/usr/bin/env python3
"""NCNN 推理参考实现（无 ultralytics 依赖，只用 ncnn + numpy + opencv）。

导出的 model.ncnn.param 里 end2end: false，Detect 头输出 5×8400 的
[x_center, y_center, w, h, class_score]（单类），所以这里自己做 NMS。
坐标是 640×640 letterbox 空间，要按 pad 和 scale 映射回原图。
"""
import argparse
import glob
import os

import cv2
import numpy as np


def letterbox(img, size=640, pad=114):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, s


def nms(boxes, scores, thr=0.45):
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx1 - xx0) * np.maximum(0, yy1 - yy0)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / np.maximum(a + b - inter, 1e-9)
        order = order[1:][iou <= thr]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--param', required=True)
    ap.add_argument('--bin', required=True)
    ap.add_argument('--source', required=True, help='图片或目录')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--out', default='ncnn_out')
    args = ap.parse_args()

    import ncnn

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = os.cpu_count() or 4
    net.load_param(args.param)
    net.load_model(args.bin)

    files = ([args.source] if os.path.isfile(args.source)
             else sorted(glob.glob(os.path.join(args.source, '*.jpg'))))
    os.makedirs(args.out, exist_ok=True)

    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        canvas, scale = letterbox(img, args.imgsz)
        mat = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                                   args.imgsz, args.imgsz)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)

        ex = net.create_extractor()
        ex.input('in0', mat)
        ret, out = ex.extract('out0')
        if ret != 0:
            raise RuntimeError(f'extract 失败 ret={ret}')

        arr = np.array(out)                      # (5, N)
        pred = arr[:4].T                         # (N, 4) cx cy w h
        scores = arr[4]                          # (N,)

        mask = scores >= args.conf
        pred, scores = pred[mask], scores[mask]
        dets = []
        if len(pred):
            boxes = np.stack([
                pred[:, 0] - pred[:, 2] / 2,
                pred[:, 1] - pred[:, 3] / 2,
                pred[:, 0] + pred[:, 2] / 2,
                pred[:, 1] + pred[:, 3] / 2,
            ], axis=1) / scale
            for k in nms(boxes, scores, args.iou):
                x0, y0, x1, y1 = boxes[k]
                dets.append((float(scores[k]), x0, y0, x1, y1))
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 2)
                cv2.putText(img, f'{scores[k]:.2f}', (int(x0), int(y0) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        dst = os.path.join(args.out, os.path.basename(f))
        cv2.imwrite(dst, img)
        print(f'{os.path.basename(f)}: {len(dets)} dets -> {dst}')


if __name__ == '__main__':
    main()
