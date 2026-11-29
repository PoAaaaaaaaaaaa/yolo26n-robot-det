#!/usr/bin/env python3
"""用 NCNN 模型跑整段视频，输出带框的视频与检测计数。

只依赖 ncnn + numpy + opencv，不装 torch / ultralytics，方便在移动端或
树莓派这类没有 CUDA 的环境里直接验证。
"""
import argparse
import os
import time

import cv2
import numpy as np


def letterbox(img, size, pad=114):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    out = np.full((size, size, 3), pad, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s


def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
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
    ap.add_argument('--video', required=True)
    ap.add_argument('--out', default='ncnn_video.mp4')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.30)
    ap.add_argument('--iou', type=float, default=0.45)
    ap.add_argument('--stride', type=int, default=2, help='每 N 帧推理一次，中间帧沿用上次结果')
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args()

    import ncnn

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = os.cpu_count() or 4
    net.load_param(args.param)
    net.load_model(args.bin)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'打不开视频: {args.video}')
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), fps / args.stride, (W, H))

    idx = kept = 0
    dets = []
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride == 0:
            canvas, scale = letterbox(frame, args.imgsz)
            mat = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                                       args.imgsz, args.imgsz)
            mat.substract_mean_normalize([], [1 / 255.0] * 3)
            ex = net.create_extractor()
            ex.input('in0', mat)
            ret, out = ex.extract('out0')
            dets = []
            if ret == 0:
                arr = np.array(out)
                pred, scores = arr[:4].T, arr[4]
                m = scores >= args.conf
                pred, scores = pred[m], scores[m]
                if len(pred):
                    boxes = np.stack([pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2,
                                      pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2],
                                     axis=1) / scale
                    dets = [(float(scores[k]), *boxes[k]) for k in nms(boxes, scores, args.iou)]
            vis = frame.copy()
            for s, x0, y0, x1, y1 in dets:
                cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 2)
            cv2.putText(vis, f'robot={len(dets)}', (16, 96), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 0), 2)
            writer.write(vis)
            kept += len(dets)
        idx += 1
        if args.max_frames and idx >= args.max_frames:
            break

    cap.release()
    writer.release()
    dt = time.time() - t0
    print(f'frames={idx} stride={args.stride} infer_calls={idx // args.stride} '
          f'dets_total={kept} elapsed={dt:.1f}s fps={idx / max(dt, 1e-6):.1f}')
    print(f'output: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
