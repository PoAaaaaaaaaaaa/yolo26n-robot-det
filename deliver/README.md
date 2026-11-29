# YOLO26n 机器人靶检测器 · NCNN

单类目标检测，类别 `0 = robot`（射击训练场人形靶机器人）。

## 交付物

| 文件 | 大小 | 说明 |
|------|------|------|
| `yolo26n_robot_ncnn_model/model.ncnn.param` | 26,390 B | NCNN 网络结构 |
| `yolo26n_robot_ncnn_model/model.ncnn.bin` | 9,595,636 B | NCNN 权重（fp32） |
| `yolo26n_robot_best.pt` | 10,607,753 B | PyTorch 权重（可继续训练/再导出任意 imgsz） |

**输入尺寸 384×384。** 同一个 .pt 可以再导 640 版，但当前 .bin 的图是按 384 固化的。

## 指标（val 集 79 张 / 427 个框，来自训练集切分）

| 模型 | 输入 | P | R | mAP50 | mAP50-95 | 单帧推理 |
|------|------|---|---|-------|----------|----------|
| best.pt torch CPU | 640 | 0.836 | 0.657 | 0.755 | 0.542 | 143 ms |
| NCNN fp32 | 640 | 0.854 | 0.625 | 0.748 | 0.539 | 53 ms |
| **NCNN fp32（交付版）** | **384** | **0.784** | **0.588** | **0.662** | **0.442** | **15.4 ms** |

延迟测于 8 核 aarch64 CPU，非目标端实测。384 相对 640 掉 0.086 mAP50、
快 3.5 倍——远距离小目标吃亏最明显，高 <20 px 的目标基本漏。

## 输入输出契约

- 输入：`1×3×384×384`，RGB，`/255`，**不减 mean、不除 std**
- letterbox：等比缩放到 384，短边补 114 灰边
- 输出节点 `out0`，形状 `(5, 3024)`，`[cx, cy, w, h, score]`
- `end2end: false` → **必须自己做 NMS**（脚本里 IoU 阈值 0.45）
- 坐标在 384 letterbox 空间，按 `scale = 384 / max(h, w)` 反算回原图

## 用法

### Python（ncnn + numpy + opencv，不需要 torch）

```bash
pip install ncnn numpy opencv-python
python scripts/infer_ncnn.py \
  --param yolo26n_robot_ncnn_model/model.ncnn.param \
  --bin   yolo26n_robot_ncnn_model/model.ncnn.bin \
  --source your_frames/ --imgsz 384 --conf 0.30 --out out/
```

整段视频（每 2 帧推理一次）：

```bash
python scripts/infer_video.py \
  --param yolo26n_robot_ncnn_model/model.ncnn.param \
  --bin   yolo26n_robot_ncnn_model/model.ncnn.bin \
  --video input.mp4 --imgsz 384 --conf 0.30 --stride 2
```

### C++（ncnn 原生）

```cpp
ncnn::Net net;
net.opt.use_vulkan_compute = false;
net.load_param("model.ncnn.param");
net.load_model("model.ncnn.bin");

ncnn::Mat in = ncnn::Mat::from_pixels_resize(rgb.data, ncnn::Mat::PIXEL_RGB,
                                             w, h, 384, 384);
const float norm[3] = {1/255.f, 1/255.f, 1/255.f};
in.substract_mean_normalize(nullptr, norm);

ncnn::Extractor ex = net.create_extractor();
ex.input("in0", in);
ncnn::Mat out;
ex.extract("out0", out);   // 5 x 3024
```

### 后处理参考

```python
pred = out[:4].T          # (3024, 4) cx cy w h
scores = out[4]           # (3024,)
keep = scores >= 0.30
boxes = np.stack([pred[:,0]-pred[:,2]/2, pred[:,1]-pred[:,3]/2,
                  pred[:,0]+pred[:,2]/2, pred[:,1]+pred[:,3]/2], 1)[keep] / scale
# 对 boxes 做 NMS(IoU=0.45)
```

## 训练来源

- 数据集：235 秒录屏，2 fps 抽帧 472 张，双 COCO-person 检测器自动标注
- 云端：GitHub Actions CPU runner，111 轮（早停 patience=30，最佳第 23 轮附近），
  imgsz 640、batch 16、`close_mosaic=10`、`cache=ram`
- 仓库：https://github.com/PoAaaaaaaaaaaa/yolo26n-robot-det

## 已知限制

- 标注是模型自动生成，不是人工标注。距离 >15 m 的目标（高 <30 px）召回偏低
- 只见过这一张地图/一种光照，换场景需要补数据重训
- 框贴合躯干，脚部与手臂伸展常被裁掉，宽高比偏瘦
- 单类模型，`nc=1`，不要拿它当通用人物检测器用
