#!/usr/bin/env python3
"""
使用Ultralytics源码进行训练的脚本
演示如何直接使用源码进行模型训练
"""

import os
import sys
import time
from pathlib import Path

# 添加源码路径到Python路径
current_dir = Path(__file__).parent.parent
sys.path.insert(0, str(current_dir))

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.engine.model import Model
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG

def main():
    print("🚀 使用Ultralytics源码进行训练")
    print("=" * 50)
    
    # 1. 检查源码环境
    print("\n📋 步骤1: 检查源码环境")
    print("-" * 30)
    
    print(f"✅ 当前工作目录: {os.getcwd()}")
    print(f"✅ Ultralytics源码路径: {current_dir}")
    print(f"✅ Python路径包含源码: {'ultralytics' in sys.modules}")
    
    # 2. 使用源码进行训练
    print("\n📚 步骤2: 使用源码训练模型")
    print("-" * 30)
    
    # 检查是否已经有训练好的模型
    best_model_path = "source_training/experiment/weights/best.pt"
    if os.path.exists(best_model_path):
        print(f"✅ 发现已训练的模型: {best_model_path}")
        model = YOLO(best_model_path)
    else:
        print("🔄 开始使用源码训练新模型...")
        
        # 方法1: 使用YOLO类（推荐）
        model = YOLO('yolo11n.pt')
        
        # 训练参数
        results = model.train(
            data='coco8.yaml',
            epochs=5,                # 训练轮数
            imgsz=640,               # 图片尺寸
            batch=8,                 # 批次大小
            device=0,                # GPU设备
            workers=4,               # 数据加载线程数
            patience=3,              # 早停耐心值
            save=True,               # 保存模型
            project='source_training', # 项目名称
            name='experiment',       # 实验名称
            verbose=True,            # 详细输出
            # 源码特定参数
            amp=True,                # 自动混合精度
            cache=False,             # 缓存图片
            close_mosaic=10,         # 关闭mosaic增强的轮数
            cos_lr=False,            # 余弦学习率调度
            deterministic=True,      # 确定性训练
        )
        
        print("✅ 源码训练完成！")
        print(f"📁 训练结果保存在: {results.save_dir}")
    
    # 3. 验证模型
    print("\n🔍 步骤3: 验证模型")
    print("-" * 30)
    
    # 验证模型性能
    metrics = model.val(data='coco8.yaml')
    print("✅ 验证完成！")
    print(f"📊 mAP@0.5: {metrics.box.map50:.3f}")
    print(f"📊 mAP@0.5:0.95: {metrics.box.map:.3f}")
    
    # 4. 源码训练的高级功能
    print("\n⚙️ 步骤4: 源码训练的高级功能")
    print("-" * 30)
    
    # 获取训练器实例
    trainer = model.trainer
    
    print(f"🔧 训练器类型: {type(trainer).__name__}")
    print(f"📊 训练器配置: {trainer.args}")
    print(f"🎯 当前epoch: {trainer.epoch}")
    print(f"📈 学习率: {trainer.lr}")
    
    # 5. 自定义训练配置
    print("\n🔧 步骤5: 自定义训练配置")
    print("-" * 30)
    
    # 创建自定义配置
    custom_cfg = get_cfg(DEFAULT_CFG)
    custom_cfg.update({
        'epochs': 3,
        'imgsz': 640,
        'batch': 4,
        'device': 0,
        'workers': 2,
        'patience': 2,
        'save': True,
        'project': 'custom_source_training',
        'name': 'custom_experiment',
        'verbose': True,
        # 自定义参数
        'lr0': 0.01,                # 初始学习率
        'lrf': 0.01,                # 最终学习率
        'momentum': 0.937,          # 动量
        'weight_decay': 0.0005,     # 权重衰减
        'warmup_epochs': 3.0,       # 预热轮数
        'warmup_momentum': 0.8,     # 预热动量
        'warmup_bias_lr': 0.1,      # 预热偏置学习率
        'box': 7.5,                 # 边界框损失权重
        'cls': 0.5,                 # 分类损失权重
        'dfl': 1.5,                 # DFL损失权重
        'pose': 12.0,               # 姿态损失权重
        'kobj': 1.0,                # 关键点损失权重
        'label_smoothing': 0.0,     # 标签平滑
        'nbs': 64,                  # 标称批次大小
        'overlap_mask': True,       # 重叠掩码
        'mask_ratio': 4,            # 掩码比率
        'dropout': 0.0,             # Dropout
        'val': True,                # 验证
        'plots': True,              # 绘制图表
    })
    
    print("✅ 自定义配置创建完成")
    print(f"📋 配置参数数量: {len(custom_cfg)}")
    
    # 6. 使用自定义配置训练
    print("\n🎯 步骤6: 使用自定义配置训练")
    print("-" * 30)
    
    # 检查是否已经有自定义训练的模型
    custom_model_path = "custom_source_training/custom_experiment/weights/best.pt"
    if not os.path.exists(custom_model_path):
        print("🔄 开始使用自定义配置训练...")
        
        # 使用自定义配置训练
        custom_model = YOLO('yolo11n.pt')
        
        # 应用自定义配置
        custom_results = custom_model.train(
            data='coco8.yaml',
            **custom_cfg
        )
        
        print("✅ 自定义配置训练完成！")
        print(f"📁 训练结果保存在: {custom_results.save_dir}")
    else:
        print(f"✅ 发现自定义训练模型: {custom_model_path}")
        custom_model = YOLO(custom_model_path)
    
    # 7. 源码训练的优势
    print("\n💡 步骤7: 源码训练的优势")
    print("-" * 30)
    
    print("🔧 源码训练的优势:")
    print("   1. 完全控制训练过程")
    print("   2. 可以修改模型架构")
    print("   3. 自定义损失函数")
    print("   4. 调试和优化更容易")
    print("   5. 支持最新功能")
    print("   6. 可以添加自定义回调")
    print("   7. 更好的错误追踪")
    
    # 8. 源码训练的最佳实践
    print("\n📚 步骤8: 源码训练的最佳实践")
    print("-" * 30)
    
    print("🎯 源码训练最佳实践:")
    print("   1. 使用版本控制管理代码")
    print("   2. 记录实验配置和结果")
    print("   3. 使用配置文件管理参数")
    print("   4. 实现自定义数据加载器")
    print("   5. 添加自定义评估指标")
    print("   6. 使用TensorBoard监控训练")
    print("   7. 实现模型检查点保存")
    print("   8. 添加早停和学习率调度")
    
    print("\n" + "=" * 50)
    print("🎉 源码训练演示完成！")
    print("\n📁 生成的文件:")
    print("   - 标准训练: source_training/experiment/")
    print("   - 自定义训练: custom_source_training/custom_experiment/")
    
    print("\n🔧 下一步:")
    print("   1. 修改模型架构")
    print("   2. 自定义损失函数")
    print("   3. 添加自定义数据增强")
    print("   4. 实现自定义评估指标")
    print("   5. 优化训练流程")

if __name__ == "__main__":
    main() 