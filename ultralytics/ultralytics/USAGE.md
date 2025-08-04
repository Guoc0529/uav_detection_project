# 📖 使用说明

## 🎯 项目结构说明

项目已经整理为以下结构：

```
.
├── README.md                 # 项目主文档
├── yolo11n.pt               # 预训练模型
├── scripts/                 # 脚本目录
│   ├── train.sh            # 训练脚本
│   ├── prepare_dataset.py  # 数据集准备工具
│   └── yolo_demo.py        # 演示脚本
├── docs/training/          # 训练文档
│   ├── training_guide.md   # 详细训练指南
│   └── QUICK_START.md      # 快速开始指南
├── data/                   # 数据配置
│   ├── my_dataset.yaml     # 数据集配置
│   ├── example_dataset.yaml # 示例配置
│   └── sample_label.txt    # 标注格式示例
└── dataset/                # 数据集目录
    ├── train/images/       # 训练图片
    ├── train/labels/       # 训练标注
    ├── val/images/         # 验证图片
    └── val/labels/         # 验证标注
```

## 🚀 快速使用

### 1. 准备数据集

```bash
# 进入项目目录
cd /home/guo/conda/ultralytics/ultralytics

# 使用数据集准备工具
python scripts/prepare_dataset.py --classes "person" "car" "dog"
```

### 2. 添加您的数据

```bash
# 将训练图片放入训练目录
cp your_train_images/* dataset/train/images/

# 将验证图片放入验证目录
cp your_val_images/* dataset/val/images/

# 将标注文件放入对应目录
cp your_train_labels/* dataset/train/labels/
cp your_val_labels/* dataset/val/labels/
```

### 3. 修改配置

编辑 `data/my_dataset.yaml` 文件，修改类别名称：

```yaml
# 修改为您的实际类别
names: ['your_class1', 'your_class2', 'your_class3']
```

### 4. 开始训练

```bash
# 方法1: 使用训练脚本
./scripts/train.sh

# 方法2: 直接使用yolo命令
yolo train model=yolo11n.pt data=data/my_dataset.yaml epochs=100
```

## 📚 文档导航

- **主文档**: `README.md`
- **快速开始**: `docs/training/QUICK_START.md`
- **详细指南**: `docs/training/training_guide.md`
- **使用说明**: `USAGE.md` (本文件)

## 🔧 脚本使用

### 数据集准备脚本
```bash
python scripts/prepare_dataset.py --help
python scripts/prepare_dataset.py --classes "person" "car" --output-yaml my_custom_dataset.yaml
```

### 训练脚本
```bash
# 从项目根目录运行
./scripts/train.sh

# 或从scripts目录运行
cd scripts && ./train.sh
```

### 演示脚本
```bash
python scripts/yolo_demo.py
```

## 📊 数据集格式

### 图片格式
- 支持: JPG, PNG, BMP, TIFF
- 建议: 统一尺寸，清晰图片

### 标注格式 (YOLO格式)
```
class_id center_x center_y width height
```

示例:
```
0 0.5 0.5 0.2 0.3  # 类别0，中心点(0.5,0.5)，宽0.2，高0.3
1 0.7 0.8 0.1 0.2  # 类别1，中心点(0.7,0.8)，宽0.1，高0.2
```

## 🎯 训练监控

训练过程中会显示：
- 损失曲线
- mAP指标
- 学习率变化
- 训练速度

训练结果保存在 `runs/train/` 目录。

## 💡 提示

1. **数据质量**: 确保标注准确，图片清晰
2. **类别平衡**: 每个类别的样本数量尽量平衡
3. **路径检查**: 确保配置文件中的路径正确
4. **GPU使用**: 确保CUDA环境正确配置

## 🆘 常见问题

### 找不到配置文件
```bash
# 检查配置文件是否存在
ls -la data/my_dataset.yaml
```

### 找不到数据集
```bash
# 检查数据集目录结构
tree dataset/
```

### 训练脚本权限问题
```bash
# 添加执行权限
chmod +x scripts/train.sh
```

### 内存不足
```bash
# 减小批次大小
yolo train model=yolo11n.pt data=data/my_dataset.yaml batch=8
```

现在您可以开始使用整理好的项目结构进行训练了！🎉 