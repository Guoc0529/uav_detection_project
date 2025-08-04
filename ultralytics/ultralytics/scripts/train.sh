#!/bin/bash

# YOLO v11 训练脚本
# 使用方法: ./train.sh

echo "🚀 开始YOLO v11训练..."

# 检查数据集配置文件是否存在
if [ ! -f "../data/my_dataset.yaml" ]; then
    echo "❌ 错误: 找不到数据集配置文件 ../data/my_dataset.yaml"
    echo "请先创建数据集配置文件"
    exit 1
fi

# 检查数据集目录是否存在
if [ ! -d "../dataset" ]; then
    echo "❌ 错误: 找不到数据集目录 ../dataset/"
    echo "请按照以下结构准备数据集:"
    echo "dataset/"
    echo "├── train/"
    echo "│   ├── images/"
    echo "│   └── labels/"
    echo "└── val/"
    echo "    ├── images/"
    echo "    └── labels/"
    exit 1
fi

# 训练参数
MODEL="../yolo11n.pt"           # 预训练模型
DATA="../data/my_dataset.yaml"   # 数据集配置文件
EPOCHS=100                   # 训练轮数
IMG_SIZE=640                 # 输入图片尺寸
BATCH_SIZE=16                # 批次大小
DEVICE=0                     # GPU设备 (0=第一个GPU, cpu=CPU)
WORKERS=8                    # 数据加载线程数
PATIENCE=50                  # 早停耐心值
PROJECT="my_yolo_project"    # 项目名称
NAME="experiment_1"          # 实验名称

echo "📋 训练配置:"
echo "  模型: $MODEL"
echo "  数据集: $DATA"
echo "  轮数: $EPOCHS"
echo "  图片尺寸: $IMG_SIZE"
echo "  批次大小: $BATCH_SIZE"
echo "  设备: $DEVICE"
echo "  项目: $PROJECT"
echo "  实验: $NAME"

# 开始训练
echo "🎯 开始训练..."
yolo train \
    model=$MODEL \
    data=$DATA \
    epochs=$EPOCHS \
    imgsz=$IMG_SIZE \
    batch=$BATCH_SIZE \
    device=$DEVICE \
    workers=$WORKERS \
    patience=$PATIENCE \
    save=True \
    project=$PROJECT \
    name=$NAME \
    verbose=True

echo "✅ 训练完成！"
echo "📁 训练结果保存在: $PROJECT/$NAME/"
echo "🔍 最佳模型: $PROJECT/$NAME/weights/best.pt"
echo "📊 最后模型: $PROJECT/$NAME/weights/last.pt" 