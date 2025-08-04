# YOLO v11 训练项目

这是一个基于Ultralytics YOLO v11的自定义数据训练项目。

## 📁 项目结构

```
.
├── README.md                 # 项目说明文档
├── yolo11n.pt               # 预训练模型
├── bus.jpg                  # 测试图片
├── scripts/                 # 脚本目录
│   ├── train.sh            # 训练脚本
│   ├── prepare_dataset.py  # 数据集准备工具
│   └── yolo_demo.py        # 演示脚本
├── docs/                   # 文档目录
│   └── training/           # 训练相关文档
│       ├── training_guide.md    # 详细训练指南
│       └── QUICK_START.md       # 快速开始指南
├── data/                   # 数据配置目录
│   ├── my_dataset.yaml     # 数据集配置文件
│   ├── example_dataset.yaml # 示例配置文件
│   └── sample_label.txt    # 标注格式示例
└── dataset/                # 数据集目录
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

## 🚀 快速开始

### 1. 激活环境
```bash
conda activate yolo11
```

### 2. 准备数据
```bash
# 使用数据集准备工具
python scripts/prepare_dataset.py --classes "person" "car" "dog"
```

### 3. 开始训练
```bash
# 使用训练脚本
./scripts/train.sh

# 或直接使用yolo命令
yolo train model=yolo11n.pt data=data/my_dataset.yaml epochs=100
```

## 📚 文档

- **快速开始**: [docs/training/QUICK_START.md](docs/training/QUICK_START.md)
- **详细指南**: [docs/training/training_guide.md](docs/training/training_guide.md)

## 🔧 脚本说明

| 脚本 | 说明 |
|------|------|
| `scripts/train.sh` | 自动化训练脚本 |
| `scripts/prepare_dataset.py` | 数据集准备工具 |
| `scripts/yolo_demo.py` | YOLO演示脚本 |

## 📊 数据集配置

数据集配置文件位于 `data/` 目录：
- `my_dataset.yaml` - 您的数据集配置
- `example_dataset.yaml` - 示例配置
- `sample_label.txt` - 标注格式示例

## 🎯 使用步骤

1. **准备数据**: 将图片和标注文件放入 `dataset/` 目录
2. **修改配置**: 编辑 `data/my_dataset.yaml` 中的类别名称
3. **开始训练**: 运行 `./scripts/train.sh`
4. **查看结果**: 训练结果保存在 `runs/train/` 目录

## 📝 注意事项

- 确保标注文件格式正确（YOLO格式）
- 图片和标注文件需要一一对应
- 训练前检查数据集配置文件的路径设置

## 🆘 获取帮助

- 查看详细文档: `docs/training/`
- 检查示例文件: `data/`
- 运行演示脚本: `python scripts/yolo_demo.py`
