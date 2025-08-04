#!/usr/bin/env python3
"""
创建新的 YOLO 模型文件
基于 YOLO11n 架构创建自定义模型
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn

# 添加源码路径到Python路径
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir / 'ultralytics'))

from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG

def create_custom_yolo_model():
    """创建自定义 YOLO 模型"""
    
    print("🚀 创建新的 YOLO 模型")
    print("=" * 50)
    
    # 1. 加载基础模型
    print("\n📚 步骤1: 加载基础模型")
    print("-" * 30)
    
    base_model_path = '/home/guo/conda/ultralytics/ultralytics/yolo11n.pt'
    if not os.path.exists(base_model_path):
        print(f"❌ 基础模型不存在: {base_model_path}")
        return None
    
    print(f"✅ 加载基础模型: {base_model_path}")
    base_model = YOLO(base_model_path)
    
    # 2. 获取模型配置
    print("\n🔧 步骤2: 获取模型配置")
    print("-" * 30)
    
    # 获取模型架构
    model = base_model.model
    print(f"📊 模型类型: {type(model).__name__}")
    print(f"📊 参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. 创建新的模型配置
    print("\n⚙️ 步骤3: 创建新模型配置")
    print("-" * 30)
    
    # 创建新的配置
    cfg = get_cfg(DEFAULT_CFG)
    cfg.update({
        'model': 'yolo11n.yaml',  # 使用 YOLO11n 架构
        'data': 'ultralytics/ultralytics/ultralytics/cfg/datasets/anti-uav-rgbt.yaml',
        'epochs': 0,  # 新模型，未训练
        'imgsz': 640,
        'batch': 8,
        'device': 'cpu',  # 创建时使用 CPU
        'workers': 4,
        'patience': 10,
        'save': True,
        'project': 'custom_models',
        'name': 'anti_uav_yolo11n',
        'verbose': True,
        # 优化器参数
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        # 损失权重
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        # 数据增强
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        # 其他参数
        'label_smoothing': 0.0,
        'nbs': 64,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
        'close_mosaic': 10,
        'cos_lr': True,
        'deterministic': True,
    })
    
    print("✅ 新模型配置创建完成")
    
    # 4. 创建新的模型实例
    print("\n🔨 步骤4: 创建新模型实例")
    print("-" * 30)
    
    # 创建新的检测模型
    new_model = DetectionModel(cfg.model, nc=1)  # nc=1 for UAV class
    
    # 复制预训练权重（除了最后一层）
    print("🔄 复制预训练权重...")
    
    # 获取基础模型的权重
    base_state_dict = model.state_dict()
    new_state_dict = new_model.state_dict()
    
    # 复制兼容的权重
    copied_count = 0
    for name, param in new_state_dict.items():
        if name in base_state_dict:
            if param.shape == base_state_dict[name].shape:
                new_state_dict[name] = base_state_dict[name]
                copied_count += 1
            else:
                print(f"⚠️  跳过形状不匹配的层: {name}")
        else:
            print(f"⚠️  跳过新模型中的层: {name}")
    
    print(f"✅ 复制了 {copied_count} 个权重层")
    
    # 加载权重到新模型
    new_model.load_state_dict(new_state_dict, strict=False)
    
    # 5. 保存新模型
    print("\n💾 步骤5: 保存新模型")
    print("-" * 30)
    
    # 创建保存目录
    save_dir = Path('custom_models/anti_uav_yolo11n')
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存模型权重
    model_path = save_dir / 'model.pt'
    torch.save({
        'model': new_model.state_dict(),
        'optimizer': None,
        'epoch': 0,
        'best_fitness': 0.0,
        'model_info': {
            'model': 'yolo11n',
            'nc': 1,
            'names': ['UAV'],
            'stride': 32,
            'imgsz': 640,
            'batch': 8,
            'epochs': 0,
            'device': 'cpu',
            'project': 'custom_models',
            'name': 'anti_uav_yolo11n',
        },
        'date': '2024-01-01',
        'version': '1.0.0',
        'description': 'Custom YOLO11n model for Anti-UAV-RGBT dataset',
    }, model_path)
    
    print(f"✅ 新模型已保存: {model_path}")
    
    # 6. 创建 YOLO 兼容的模型文件
    print("\n🎯 步骤6: 创建 YOLO 兼容模型")
    print("-" * 30)
    
    # 创建 YOLO 模型实例
    yolo_model = YOLO(model_path)
    
    # 保存为 YOLO 格式
    yolo_path = save_dir / 'yolo11n_anti_uav.pt'
    yolo_model.save(yolo_path)
    
    print(f"✅ YOLO 兼容模型已保存: {yolo_path}")
    
    # 7. 模型信息
    print("\n📋 模型信息")
    print("-" * 30)
    
    print(f"🔧 模型架构: YOLO11n")
    print(f"📊 类别数: 1 (UAV)")
    print(f"📊 参数量: {sum(p.numel() for p in new_model.parameters()):,}")
    print(f"📊 可训练参数: {sum(p.numel() for p in new_model.parameters() if p.requires_grad):,}")
    print(f"📁 模型路径: {yolo_path}")
    
    # 检查文件大小
    file_size = yolo_path.stat().st_size / (1024 * 1024)
    print(f"📦 文件大小: {file_size:.1f} MB")
    
    print("\n" + "=" * 50)
    print("🎉 新模型创建完成！")
    
    print("\n🔧 使用方法:")
    print(f"   from ultralytics import YOLO")
    print(f"   model = YOLO('{yolo_path}')")
    print(f"   results = model('path/to/image.jpg')")
    
    return str(yolo_path)

def main():
    """主函数"""
    try:
        model_path = create_custom_yolo_model()
        if model_path:
            print(f"\n✅ 新模型创建成功: {model_path}")
        else:
            print("\n❌ 模型创建失败")
    except Exception as e:
        print(f"\n❌ 创建模型时出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 