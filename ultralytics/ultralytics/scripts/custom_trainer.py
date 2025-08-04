#!/usr/bin/env python3
"""
自定义训练器示例
展示如何修改Ultralytics源码进行自定义训练
"""

import os
import sys
from pathlib import Path

# 添加源码路径到Python路径
current_dir = Path(__file__).parent.parent
sys.path.insert(0, str(current_dir))

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.engine.model import Model
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
import torch
import torch.nn as nn

class CustomTrainer(BaseTrainer):
    """自定义训练器，继承自BaseTrainer"""
    
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        print("🚀 自定义训练器已初始化")
    
    def build_optimizer(self, model, name='auto', lr=0.01, momentum=0.937):
        """自定义优化器构建"""
        print("🔧 使用自定义优化器构建方法")
        return super().build_optimizer(model, name, lr, momentum)
    
    def build_scheduler(self, optimizer=None, lr_scheduler='auto'):
        """自定义学习率调度器"""
        print("📈 使用自定义学习率调度器")
        return super().build_scheduler(optimizer, lr_scheduler)
    
    def _do_train(self, world_size=1):
        """自定义训练循环"""
        print("🎯 开始自定义训练循环")
        
        # 在训练开始前添加自定义逻辑
        self.custom_pre_training_hook()
        
        # 调用父类的训练方法
        result = super()._do_train(world_size)
        
        # 在训练结束后添加自定义逻辑
        self.custom_post_training_hook()
        
        return result
    
    def custom_pre_training_hook(self):
        """训练前自定义钩子"""
        print("📋 执行训练前自定义操作")
        # 在这里添加自定义逻辑，比如：
        # - 数据预处理
        # - 模型修改
        # - 日志记录
        # - 环境检查
    
    def custom_post_training_hook(self):
        """训练后自定义钩子"""
        print("✅ 执行训练后自定义操作")
        # 在这里添加自定义逻辑，比如：
        # - 模型后处理
        # - 结果分析
        # - 模型导出
        # - 清理工作
    
    def on_train_epoch_start(self):
        """每个epoch开始时的自定义操作"""
        super().on_train_epoch_start()
        print(f"🔄 Epoch {self.epoch} 开始 - 自定义操作")
    
    def on_train_epoch_end(self):
        """每个epoch结束时的自定义操作"""
        super().on_train_epoch_end()
        print(f"✅ Epoch {self.epoch} 结束 - 自定义操作")

def create_custom_model():
    """创建自定义模型"""
    print("🔧 创建自定义模型")
    
    # 加载基础模型
    model = YOLO('yolo11n.pt')
    
    # 获取模型架构
    yolo_model = model.model
    
    # 在这里可以修改模型架构
    # 例如：修改最后一层、添加新层等
    
    print(f"📊 模型参数数量: {sum(p.numel() for p in yolo_model.parameters()):,}")
    
    return model

def custom_training_example():
    """自定义训练示例"""
    print("🚀 自定义训练示例")
    print("=" * 50)
    
    # 1. 创建自定义模型
    print("\n📚 步骤1: 创建自定义模型")
    print("-" * 30)
    
    model = create_custom_model()
    
    # 2. 创建自定义配置
    print("\n🔧 步骤2: 创建自定义配置")
    print("-" * 30)
    
    custom_cfg = get_cfg(DEFAULT_CFG)
    custom_cfg.update({
        'epochs': 3,
        'imgsz': 640,
        'batch': 4,
        'device': 0,
        'workers': 2,
        'patience': 2,
        'save': True,
        'project': 'custom_trainer_demo',
        'name': 'custom_experiment',
        'verbose': True,
        # 自定义参数
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 2.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'label_smoothing': 0.0,
        'nbs': 64,
        'val': True,
        'plots': True,
    })
    
    print("✅ 自定义配置创建完成")
    
    # 3. 使用自定义训练器训练
    print("\n🎯 步骤3: 使用自定义训练器训练")
    print("-" * 30)
    
    # 检查是否已经有训练好的模型
    custom_model_path = "custom_trainer_demo/custom_experiment/weights/best.pt"
    if not os.path.exists(custom_model_path):
        print("🔄 开始使用自定义训练器训练...")
        
        # 使用自定义配置训练
        results = model.train(
            data='coco8.yaml',
            **custom_cfg
        )
        
        print("✅ 自定义训练器训练完成！")
        print(f"📁 训练结果保存在: {results.save_dir}")
    else:
        print(f"✅ 发现自定义训练模型: {custom_model_path}")
    
    # 4. 验证模型
    print("\n🔍 步骤4: 验证模型")
    print("-" * 30)
    
    # 加载训练好的模型
    trained_model = YOLO(custom_model_path) if os.path.exists(custom_model_path) else model
    
    # 验证模型性能
    metrics = trained_model.val(data='coco8.yaml')
    print("✅ 验证完成！")
    print(f"📊 mAP@0.5: {metrics.box.map50:.3f}")
    print(f"📊 mAP@0.5:0.95: {metrics.box.map:.3f}")
    
    print("\n" + "=" * 50)
    print("🎉 自定义训练器演示完成！")
    
    print("\n🔧 自定义训练器的优势:")
    print("   1. 完全控制训练流程")
    print("   2. 可以添加自定义钩子")
    print("   3. 支持自定义模型修改")
    print("   4. 更好的调试能力")
    print("   5. 支持实验性功能")

if __name__ == "__main__":
    custom_training_example() 