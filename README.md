# UAV Detection Project

基于 YOLO11 的无人机检测项目，使用 Anti-UAV-RGBT 数据集进行训练。

## 项目结构

```
uav_detection_project/
├── README.md                    # 项目说明文档
├── project_config.yaml          # 项目配置文件
├── start_training.py            # 启动脚本（推荐使用）
├── prepare_anti_uav_rgbt.py     # 数据预处理脚本
├── train_anti_uav_rgbt.py       # 训练脚本
├── run_anti_uav_training.py     # 完整训练流程脚本
├── create_new_model.py          # 创建新模型脚本
├── ultralytics/                 # Ultralytics 源码
│   └── ultralytics/
│       └── ultralytics/
│           └── cfg/
│               └── datasets/
│                   └── anti-uav-rgbt.yaml  # 数据集配置文件
└── datasets/                    # 数据集目录
    ├── Anti-UAV-RGBT/           # 原始数据集
    └── Anti-UAV-RGBT-yolo/      # YOLO 格式数据集
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (推荐)
- OpenCV
- Ultralytics

## 快速开始

### 1. 激活虚拟环境
```bash
conda activate yolo11
```

### 2. 进入项目目录
```bash
cd uav_detection_project
```

### 3. 启动训练（推荐）
```bash
python start_training.py
```

这个脚本会自动：
- 检查环境
- 验证数据集
- 执行数据预处理（如果需要）
- 开始模型训练
- 显示训练结果

## 手动执行步骤

### 1. 数据预处理
```bash
python prepare_anti_uav_rgbt.py \
    --dataset_root datasets/Anti-UAV-RGBT \
    --output_root datasets/Anti-UAV-RGBT-yolo \
    --frame_interval 5
```

### 2. 模型训练
```bash
python train_anti_uav_rgbt.py
```

## 配置说明

### 数据集配置
- **数据集**: Anti-UAV-RGBT
- **类别**: UAV (无人机)
- **帧间隔**: 5 (每5帧提取一帧)
- **训练集**: 29,924 张图片
- **验证集**: 12,407 张图片
- **测试集**: 17,082 张图片

### 模型配置
- **架构**: YOLO11n
- **输入尺寸**: 640x640
- **批次大小**: 8
- **训练轮数**: 50
- **学习率**: 0.01

### 数据增强
- **HSV 增强**: 色调、饱和度、亮度
- **几何变换**: 平移、缩放
- **翻转**: 左右翻转
- **Mosaic**: 马赛克增强

## 训练结果

训练完成后，结果保存在：
```
anti_uav_rgbt_training/experiment/
├── weights/
│   ├── best.pt      # 最佳模型
│   └── last.pt      # 最后模型
├── results.png      # 训练曲线
├── confusion_matrix.png  # 混淆矩阵
└── ...
```

## 使用训练好的模型

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('anti_uav_rgbt_training/experiment/weights/best.pt')

# 预测
results = model('path/to/image.jpg')

# 显示结果
results[0].show()
```

## 项目特点

1. **多模态支持**: 支持可见光和红外数据
2. **挑战场景**: 包含快速运动、尺度变化、低分辨率等挑战
3. **完整流程**: 从数据预处理到模型训练的完整流程
4. **配置化**: 通过 YAML 文件管理所有配置
5. **自动化**: 一键启动训练流程

## 优化建议

1. **模型架构**: 尝试更大的模型 (yolo11s, yolo11m, yolo11l)
2. **输入尺寸**: 增加输入图像尺寸 (1024, 1280)
3. **多模态融合**: 使用可见光 + 红外数据
4. **数据增强**: 调整数据增强策略
5. **超参数调优**: 使用更大的批次大小和更长的训练时间

## 故障排除

### 常见问题

1. **CUDA 内存不足**
   - 减小批次大小
   - 减小输入图像尺寸
   - 使用更小的模型

2. **数据集路径错误**
   - 检查 `project_config.yaml` 中的路径配置
   - 确保数据集文件存在

3. **依赖包缺失**
   - 安装缺失的包：`pip install package_name`
   - 检查虚拟环境是否正确激活

## 许可证

本项目基于 Ultralytics YOLO 项目，遵循相应的开源许可证。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进项目。 