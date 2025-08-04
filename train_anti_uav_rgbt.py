#!/usr/bin/env python3
"""
Anti-UAV-RGBT 数据集训练脚本
使用 YOLO 训练无人机检测模型
"""

import os
import sys
from pathlib import Path

# 添加源码路径到Python路径
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir / 'ultralytics'))

from ultralytics import YOLO
import torch

def check_dataset():
    """检查数据集是否已准备"""
    yolo_dataset_path = Path('datasets/Anti-UAV-RGBT-yolo')
    
    if not yolo_dataset_path.exists():
        print("❌ 未找到 YOLO 格式数据集")
        print("请先运行数据预处理脚本:")
        print("python prepare_anti_uav_rgbt.py")
        return False
    
    # 检查训练集
    train_images = yolo_dataset_path / 'train' / 'images'
    train_labels = yolo_dataset_path / 'train' / 'labels'
    
    if not train_images.exists() or not train_labels.exists():
        print("❌ 训练集不完整")
        return False
    
    # 统计图片和标签数量
    image_count = sum(len(list(d.iterdir())) for d in train_images.iterdir() if d.is_dir())
    label_count = sum(len(list(d.iterdir())) for d in train_labels.iterdir() if d.is_dir())
    
    print(f"✅ 数据集检查通过")
    print(f"📊 训练图片: {image_count} 张")
    print(f"📊 训练标签: {label_count} 个")
    
    return True

def train_anti_uav_model():
    """训练 Anti-UAV 检测模型"""
    
    print("🚀 Anti-UAV-RGBT 数据集训练")
    print("=" * 50)
    
    # 检查数据集
    if not check_dataset():
        return
    
    # 检查 GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🔧 使用设备: {device}")
    
    if device == 'cuda':
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
        print(f"🎮 GPU 内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 创建模型
    print("\n📚 创建模型...")
    # 使用本地权重文件，避免下载
    local_weights = Path(__file__).parent / 'ultralytics' / 'ultralytics' / 'yolo11n.pt'
    if local_weights.exists():
        print(f"✅ 使用本地权重文件: {local_weights}")
        model = YOLO(str(local_weights))
    else:
        print(f"❌ 本地权重文件不存在: {local_weights}")
        return
    
    # 训练配置
    print("\n🔧 配置训练参数...")
    
    # 检查是否已经有训练好的模型
    best_model_path = "anti_uav_rgbt_training/experiment/weights/best.pt"
    if os.path.exists(best_model_path):
        print(f"✅ 发现已训练的模型: {best_model_path}")
        model = YOLO(best_model_path)
    else:
        print("🔄 开始训练新模型...")
        
        # 训练参数
        results = model.train(
            data='ultralytics/ultralytics/ultralytics/cfg/datasets/anti-uav-rgbt.yaml',
            epochs=50,                # 训练轮数
            imgsz=640,                # 图片尺寸
            batch=8,                  # 批次大小 (根据 GPU 内存调整)
            device=device,            # 设备
            workers=4,                # 数据加载线程数
            patience=10,              # 早停耐心值
            save=True,                # 保存模型
            project='anti_uav_rgbt_training',  # 项目名称
            name='experiment',        # 实验名称
            verbose=True,             # 详细输出
            # 优化器参数
            lr0=0.01,                 # 初始学习率
            lrf=0.01,                 # 最终学习率
            momentum=0.937,           # 动量
            weight_decay=0.0005,      # 权重衰减
            warmup_epochs=3.0,        # 预热轮数
            warmup_momentum=0.8,      # 预热动量
            warmup_bias_lr=0.1,       # 预热偏置学习率
            # 损失权重
            box=7.5,                  # 边界框损失权重
            cls=0.5,                  # 分类损失权重
            dfl=1.5,                  # DFL损失权重
            # 数据增强
            hsv_h=0.015,              # HSV-Hue增强
            hsv_s=0.7,                # HSV-Saturation增强
            hsv_v=0.4,                # HSV-Value增强
            degrees=0.0,              # 旋转增强 (无人机检测通常不需要)
            translate=0.1,            # 平移增强
            scale=0.5,                # 缩放增强
            shear=0.0,                # 剪切增强
            perspective=0.0,          # 透视增强
            flipud=0.0,               # 上下翻转 (无人机检测通常不需要)
            fliplr=0.5,               # 左右翻转
            mosaic=1.0,               # Mosaic增强
            mixup=0.0,                # Mixup增强
            copy_paste=0.0,           # Copy-paste增强
            # 其他参数
            label_smoothing=0.0,      # 标签平滑
            nbs=64,                   # 标称批次大小
            overlap_mask=True,        # 重叠掩码
            mask_ratio=4,             # 掩码比率
            dropout=0.0,              # Dropout
            val=True,                 # 验证
            plots=True,               # 绘制图表
            # 无人机检测特定参数
            close_mosaic=10,          # 关闭mosaic增强的轮数
            cos_lr=True,              # 余弦学习率调度
            deterministic=True,       # 确定性训练
            amp=False,                # 禁用自动混合精度，避免下载检查
        )
        
        print("✅ 训练完成！")
        print(f"📁 训练结果保存在: {results.save_dir}")
    
    # 验证模型
    print("\n🔍 验证模型性能...")
    metrics = model.val(data='ultralytics/ultralytics/ultralytics/cfg/datasets/anti-uav-rgbt.yaml')
    
    print("✅ 验证完成！")
    print(f"📊 mAP@0.5: {metrics.box.map50:.3f}")
    print(f"📊 mAP@0.5:0.95: {metrics.box.map:.3f}")
    print(f"📊 Precision: {metrics.box.mp:.3f}")
    print(f"📊 Recall: {metrics.box.mr:.3f}")
    
    # 模型信息
    print("\n📋 模型信息:")
    print(f"🔧 模型类型: {type(model).__name__}")
    print(f"📊 参数量: {sum(p.numel() for p in model.model.parameters()):,}")
    print(f"📊 可训练参数: {sum(p.numel() for p in model.model.parameters() if p.requires_grad):,}")
    
    # 保存最佳模型路径
    best_model_path = "anti_uav_rgbt_training/experiment/weights/best.pt"
    if os.path.exists(best_model_path):
        print(f"🎯 最佳模型: {best_model_path}")
    
    print("\n" + "=" * 50)
    print("🎉 Anti-UAV-RGBT 训练完成！")
    
    print("\n🔧 下一步建议:")
    print("   1. 使用训练好的模型进行推理")
    print("   2. 在测试集上评估性能")
    print("   3. 尝试不同的模型架构 (yolo11s, yolo11m, yolo11l, yolo11x)")
    print("   4. 调整超参数优化性能")
    print("   5. 使用多模态数据 (可见光 + 红外)")
    
    print("\n💡 无人机检测的特殊考虑:")
    print("   - 目标通常较小，建议使用更大的输入尺寸")
    print("   - 考虑使用 FPN 结构增强小目标检测")
    print("   - 数据增强时避免过度旋转和翻转")
    print("   - 可以使用多尺度训练提高鲁棒性")

if __name__ == "__main__":
    train_anti_uav_model() 