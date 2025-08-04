# YOLO v11 自定义数据训练指南

## 📋 训练前准备

### 1. 数据格式要求

YOLO v11支持以下数据格式：
- **YOLO格式** (推荐): `.txt` 标注文件
- **COCO格式**: `.json` 标注文件
- **Pascal VOC格式**: `.xml` 标注文件

### 2. 目录结构

```
dataset/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels/
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
├── val/
│   ├── images/
│   │   ├── val1.jpg
│   │   ├── val2.jpg
│   │   └── ...
│   └── labels/
│       ├── val1.txt
│       ├── val2.txt
│       └── ...
└── test/ (可选)
    ├── images/
    └── labels/
```

### 3. 标注格式 (YOLO格式)

每个 `.txt` 文件对应一张图片，格式为：
```
class_id center_x center_y width height
```

例如：
```
0 0.5 0.5 0.2 0.3
1 0.7 0.8 0.1 0.2
```

## 🛠️ 训练步骤

### 步骤1: 创建数据集配置文件

创建 `my_dataset.yaml`:

```yaml
# 数据集路径
path: /path/to/your/dataset  # 数据集根目录
train: train/images          # 训练图片路径 (相对于path)
val: val/images              # 验证图片路径 (相对于path)
test: test/images            # 测试图片路径 (可选)

# 类别数量和名称
nc: 2  # 类别数量
names: ['class1', 'class2']  # 类别名称列表
```

### 步骤2: 开始训练

```bash
# 基本训练命令
yolo train model=yolo11n.pt data=my_dataset.yaml epochs=100 imgsz=640

# 高级训练命令
yolo train \
  model=yolo11n.pt \
  data=my_dataset.yaml \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  device=0 \
  workers=8 \
  patience=50 \
  save=True \
  project=my_project \
  name=my_experiment
```

### 步骤3: 训练参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `model` | 预训练模型 | yolo11n.pt |
| `data` | 数据集配置文件 | - |
| `epochs` | 训练轮数 | 100 |
| `imgsz` | 输入图片尺寸 | 640 |
| `batch` | 批次大小 | 16 |
| `device` | 设备 (0=GPU, cpu=CPU) | 0 |
| `workers` | 数据加载线程数 | 8 |
| `patience` | 早停耐心值 | 50 |
| `save` | 保存最佳模型 | True |
| `project` | 项目名称 | runs/train |
| `name` | 实验名称 | exp |

## 📊 训练监控

### 1. 实时监控
训练过程中会显示：
- 损失曲线
- 精度指标
- 学习率变化
- 训练速度

### 2. 查看训练结果
```bash
# 查看训练日志
tensorboard --logdir runs/train

# 或者使用Ultralytics HUB
yolo train ... --upload
```

## 🔍 模型验证

```bash
# 验证训练好的模型
yolo val model=runs/train/exp/weights/best.pt data=my_dataset.yaml

# 在测试集上验证
yolo val model=runs/train/exp/weights/best.pt data=my_dataset.yaml split=test
```

## 🚀 模型推理

```bash
# 使用训练好的模型进行预测
yolo predict model=runs/train/exp/weights/best.pt source=test_image.jpg

# Python API
from ultralytics import YOLO
model = YOLO('runs/train/exp/weights/best.pt')
results = model('test_image.jpg')
```

## 💡 训练技巧

### 1. 数据增强
```yaml
# 在数据配置文件中添加
augment:
  hsv_h: 0.015  # HSV-Hue增强
  hsv_s: 0.7    # HSV-Saturation增强
  hsv_v: 0.4    # HSV-Value增强
  degrees: 0.0  # 旋转角度
  translate: 0.1 # 平移
  scale: 0.5    # 缩放
  shear: 0.0    # 剪切
  perspective: 0.0 # 透视变换
  flipud: 0.0   # 上下翻转
  fliplr: 0.5   # 左右翻转
  mosaic: 1.0   # Mosaic增强
  mixup: 0.0    # Mixup增强
```

### 2. 学习率调度
```bash
# 使用余弦退火学习率
yolo train ... --cos-lr

# 使用线性预热
yolo train ... --warmup-epochs=3
```

### 3. 多GPU训练
```bash
# 使用多个GPU
yolo train ... --device=0,1,2,3

# 分布式训练
yolo train ... --device=0,1,2,3 --sync-bn
```

## 🐛 常见问题

### 1. 内存不足
- 减小 `batch` 大小
- 减小 `imgsz` 尺寸
- 减少 `workers` 数量

### 2. 训练不收敛
- 检查数据标注质量
- 调整学习率
- 增加训练轮数
- 检查类别平衡

### 3. 过拟合
- 增加数据增强
- 使用更大的模型
- 添加正则化
- 早停训练

## 📁 示例项目结构

```
my_yolo_project/
├── data/
│   ├── my_dataset.yaml
│   └── dataset/
│       ├── train/
│       ├── val/
│       └── test/
├── models/
│   └── yolo11n.pt
├── runs/
│   └── train/
└── scripts/
    ├── train.sh
    └── evaluate.sh
```

现在您可以开始准备数据并训练自己的YOLO模型了！🎯 