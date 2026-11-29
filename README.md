# YOLO26n 机器人靶检测器（NCNN）

从一段 235 秒、1280×800 的 FPS 射击训练场录屏自动标注出单类目标检测数据集，
在 GitHub Actions 云端训练 YOLO26n，导出 NCNN（`.param` + `.bin`）。

## 类别

| id | 名称 | 说明 |
|----|------|------|
| 0 | `robot` | 训练场人形靶机器人（站立/持枪姿态，含被击中与倒地帧） |

## 数据集

- 源视频：`screenrecorder-20261128-161053.mp4`，1280×800，119.73 fps，235.79 s
- 抽帧：`fps=2` → 472 帧 JPEG（质量 2）
- 标注：双 COCO-person 检测器（yolov8n + yolo26n）在 `imgsz=1536` 下以 `conf=0.02`
  低阈值取并集，NMS 后按三条规则过滤
  1. 中心点落在固定 HUD 区域（第一人称武器、手、小地图、弹药栏、任务面板）的框丢弃
  2. 宽 <12px 或高 <30px 丢弃（低于该尺寸不构成可识别目标）
  3. 高宽比不在 [1.05, 6.0] 丢弃（挡掉箱子、横幅、木板这类横向结构）
- 规模：1646–1785 个框 / 472 帧，其中 89–94 帧为空背景（负样本）
- 切分：`i % 6 == 0` 进 val，其余进 train。2 fps 下 val 帧与相邻 train 帧至少隔 5 帧
  （≈2.5 s），避免同刻相邻帧跨集导致指标虚高

### 标注质量的实际限制

自动标注不是人工标注。已知偏差：

- **漏标**：距离 >15 m 的目标（高 <30 px）召回明显偏低，训练时这部分是负样本
- **框偏紧**：模型给的框通常贴合躯干，省略脚部与手臂伸展，宽高比偏瘦
- **空帧偏多**：94 帧无目标，占比 20%，对单类检测是有效的负样本，但会拉低 loss 收敛速度

要提升上限必须人工过一遍 val 集；仓库里没有做这件事，所以 mAP 天花板受限于此。

## 训练

GitHub Actions，`ubuntu-latest`（4 vCPU / 16 GB，CPU 训练，无 GPU）。

| 参数 | 值 |
|------|-----|
| 权重起点 | `yolo26n.pt`（COCO 预训练，5544453 bytes） |
| epochs | 30（受 `time=5.0` 小时截断，实际约 12–15） |
| imgsz | 640 |
| batch | 16 |
| optimizer | auto（AdamW/SGD 自动选） |
| cos_lr | true |
| close_mosaic | 10 |
| cache | ram |
| amp | false（CPU 无 AMP） |
| single_cls | true |

YOLO26n 结构：260 层 / 2,504,190 参数 / 5.9 GFLOPs，`end2end=True`、`reg_max=1`
（无 DFL，端到端输出，NCNN 侧不需要 NMS 后处理）。

本机实测（8 核 aarch64 CPU）：40 张 640px 一轮 97.8 s。Actions 4 核约 2 倍耗时。

## 导出

```
ultralytics YOLO.export(format='ncnn', half=False, simplify=True)
```

产物：

```
export/ncnn_model_ncnn_model/
├── model.ncnn.param
├── model.ncnn.bin
└── README.txt
```

NCNN 侧输入 `1×3×640×640`，RGB，`/255`，无 mean/std 减法。

## 用法

```bash
pip install ultralytics==8.4.220
python scripts/make_dataset.py --images raw --labels dataset/labels --out dataset
python scripts/train.py --epochs 30 --imgsz 640 --batch 16 --time-hours 5.0
python scripts/validate.py --weights runs/detect/train/weights/best.pt
python scripts/export_ncnn.py --weights runs/detect/train/weights/best.pt --imgsz 640
```

或在 Actions 页面手动触发 `train-yolo26n-ncnn` 工作流。

## 许可

数据集来自游戏录屏，仅用于目标检测研究/个人项目。YOLO26 与 ultralytics 为 AGPL-3.0。

## 已完成的训练与导出

跑在 GitHub Actions `ubuntu-latest`（4 vCPU / 16 GB，纯 CPU），111 轮后早停
（`patience=30`，最佳约第 23 轮），耗时 1.81 小时。

| 模型 | 输入 | P | R | mAP50 | mAP50-95 | 单帧 |
|------|------|---|---|-------|----------|------|
| best.pt (torch CPU) | 640 | 0.836 | 0.657 | 0.755 | 0.542 | 143 ms |
| NCNN fp32 | 640 | 0.854 | 0.625 | 0.748 | 0.539 | 53 ms |
| NCNN fp32（交付） | 384 | 0.784 | 0.588 | 0.662 | 0.442 | 15.4 ms |

NCNN 产物在 `deliver/yolo26n_robot_ncnn_model/`：

```
model.ncnn.param   26,390 B
model.ncnn.bin  9,595,636 B
metadata.yaml
```

输入 `1×3×384×384` RGB `/255`，输出节点 `out0` 形状 `(5, 3024)`，
`end2end: false` 需要自己 NMS。推理脚本见 `deliver/scripts/`。

完整交付包（含 PyTorch 权重与示例图）：
`https://github.com/PoAaaaaaaaaaaa/yolo26n-robot-det/releases/download/train-5/yolo26n_robot_ncnn.zip`
