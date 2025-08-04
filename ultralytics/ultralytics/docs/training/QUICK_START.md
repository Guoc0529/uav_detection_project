# 🚀 YOLO v11 快速开始指南

## 📋 当前状态

✅ **环境已准备完成**
- Conda环境: `yolo11`
- Ultralytics版本: 8.3.171
- 预训练模型: `yolo11n.pt`
- 数据集结构: 已创建

## 🎯 快速开始训练

### 步骤1: 准备您的数据

1. **将图片放入训练目录**:
   ```bash
   # 训练图片
   cp your_train_images/* dataset/train/images/
   
   # 验证图片
   cp your_val_images/* dataset/val/images/
   ```

2. **将标注文件放入对应目录**:
   ```bash
   # 训练标注
   cp your_train_labels/* dataset/train/labels/
   
   # 验证标注
   cp your_val_labels/* dataset/val/labels/
   ```

### 步骤2: 修改数据集配置

编辑 `my_dataset.yaml` 文件，修改类别名称：
```yaml
# 修改为您的实际类别
names: ['your_class1', 'your_class2', 'your_class3']
```

### 步骤3: 开始训练

```bash
# 方法1: 使用训练脚本
./train.sh

# 方法2: 直接使用yolo命令
yolo train model=yolo11n.pt data=my_dataset.yaml epochs=100
```

## 📁 文件说明

| 文件 | 说明 |
|------|------|
| `my_dataset.yaml` | 数据集配置文件 |
| `train.sh` | 训练脚本 |
| `prepare_dataset.py` | 数据集准备工具 |
| `training_guide.md` | 详细训练指南 |
| `dataset/` | 数据集目录 |

## 🔧 常用命令

```bash
# 激活环境
conda activate yolo11

# 查看YOLO版本
yolo --version

# 训练模型
yolo train model=yolo11n.pt data=my_dataset.yaml epochs=100

# 验证模型
yolo val model=runs/train/exp/weights/best.pt data=my_dataset.yaml

# 预测
yolo predict model=runs/train/exp/weights/best.pt source=test_image.jpg
```

## 📊 训练监控

训练过程中会显示：
- 损失曲线
- mAP指标
- 学习率变化
- 训练速度

## 🎉 完成训练后

训练完成后，您将得到：
- `runs/train/exp/weights/best.pt` - 最佳模型
- `runs/train/exp/weights/last.pt` - 最后模型
- 训练日志和图表

## 💡 提示

1. **数据质量**: 确保标注质量高，数据分布均衡
2. **类别平衡**: 每个类别的样本数量尽量平衡
3. **图片质量**: 使用清晰、多样化的图片
4. **标注格式**: 确保标注文件格式正确

## 🆘 遇到问题？

1. 查看 `training_guide.md` 获取详细说明
2. 检查数据集格式是否正确
3. 调整训练参数（批次大小、学习率等）
4. 查看训练日志中的错误信息

现在您可以开始训练自己的YOLO模型了！🎯 