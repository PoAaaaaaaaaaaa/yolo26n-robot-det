#!/usr/bin/env python3
"""独立验证：跑 best.pt 在 val 集上，输出整体与每类指标，写入可读摘要。

mAP 数值来自 ultralytics 的 val()，不是自算近似值。
"""
import argparse
import json
import sys

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data', default='dataset/data.yaml')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.001)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--out', default='val_metrics.json')
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                  device='cpu', plots=True, verbose=False)

    box = m.box
    summary = {
        'precision': float(box.mp),
        'recall': float(box.mr),
        'mAP50': float(box.map50),
        'mAP50-95': float(box.map),
        # box.maps 是 per-class mAP50-95，box.ap50 才是 per-class mAP50
        'per_class': {
            m.names[int(c)]: {'mAP50': float(box.ap50[j]), 'mAP50-95': float(box.ap[j])}
            for j, c in enumerate(box.ap_class_index)
        },
        'speed_ms': {k: float(v) for k, v in m.speed.items()},
    }
    with open(args.out, 'w') as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print('=== VALIDATION ===')
    print(f"P={summary['precision']:.4f} R={summary['recall']:.4f} "
          f"mAP50={summary['mAP50']:.4f} mAP50-95={summary['mAP50-95']:.4f}")
    for k, v in summary['per_class'].items():
        print(f"  {k}: mAP50={v['mAP50']:.4f} mAP50-95={v['mAP50-95']:.4f}")
    print(f"speed: {summary['speed_ms']}")

    if summary['mAP50'] < 0.5:
        print('WARN: mAP50 < 0.5，权重质量不足，检查标注与训练轮数', file=sys.stderr)


if __name__ == '__main__':
    main()
