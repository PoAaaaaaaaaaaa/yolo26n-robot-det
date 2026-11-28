# 数据集

`dataset.zip` 不在仓库里（118 MB），作为 Release 资产发布在 `dataset-v1` 标签下。
下载地址：

```
https://github.com/PoAaaaaaaaaaaa/yolo26n-robot-det/releases/download/dataset-v1/dataset.zip
```

内容：

```
images/train/*.jpg  393 帧
images/val/*.jpg     79 帧
labels/train/*.txt  393 个
labels/val/*.txt     79 个
data.yaml           单类 robot
```

原始视频按 2 fps 抽帧，1280×800，JPEG q=2。标注由双 COCO-person 检测器
（yolov8n + yolo26n）在 imgsz=1280 下低阈值并集生成，再用 HUD 区域与
长宽比规则过滤。详见根目录 README 的「标注质量的实际限制」。
