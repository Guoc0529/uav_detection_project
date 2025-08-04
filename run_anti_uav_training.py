#!/usr/bin/env python3
"""
Anti-UAV-RGBT 完整训练流程
包含数据预处理和模型训练
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(command, description):
    """运行命令并显示进度"""
    print(f"\n🔄 {description}")
    print(f"💻 执行命令: {command}")
    print("-" * 50)
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ 命令执行成功")
        if result.stdout:
            print("📤 输出:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 命令执行失败: {e}")
        if e.stdout:
            print("📤 标准输出:")
            print(e.stdout)
        if e.stderr:
            print("📤 错误输出:")
            print(e.stderr)
        return False

def main():
    print("🚀 Anti-UAV-RGBT 完整训练流程")
    print("=" * 60)
    
    # 检查当前目录
    current_dir = Path.cwd()
    print(f"📁 当前工作目录: {current_dir}")
    
    # 检查数据集是否存在
    dataset_path = Path("datasets/Anti-UAV-RGBT")
    if not dataset_path.exists():
        print(f"❌ 未找到数据集: {dataset_path}")
        print("请确保 Anti-UAV-RGBT 数据集已下载到正确位置")
        return
    
    print(f"✅ 找到数据集: {dataset_path}")
    
    # 步骤1: 数据预处理
    print("\n📋 步骤1: 数据预处理")
    print("=" * 30)
    
    # 检查是否已经预处理过
    yolo_dataset_path = Path("datasets/Anti-UAV-RGBT-yolo")
    if yolo_dataset_path.exists():
        print(f"✅ 发现已预处理的数据集: {yolo_dataset_path}")
        print("跳过数据预处理步骤")
    else:
        print("🔄 开始数据预处理...")
        
        # 运行数据预处理脚本
        if not run_command(
            "python prepare_anti_uav_rgbt.py --dataset_root datasets/Anti-UAV-RGBT --output_root datasets/Anti-UAV-RGBT-yolo --frame_interval 1",
            "数据预处理"
        ):
            print("❌ 数据预处理失败，停止训练")
            return
    
    # 步骤2: 检查预处理结果
    print("\n📋 步骤2: 检查预处理结果")
    print("=" * 30)
    
    if not yolo_dataset_path.exists():
        print("❌ 预处理后的数据集不存在")
        return
    
    # 统计数据集信息
    for split in ['train', 'val', 'test']:
        images_dir = yolo_dataset_path / split / 'images'
        labels_dir = yolo_dataset_path / split / 'labels'
        
        if images_dir.exists():
            image_count = sum(len(list(d.iterdir())) for d in images_dir.iterdir() if d.is_dir())
            label_count = sum(len(list(d.iterdir())) for d in labels_dir.iterdir() if d.is_dir())
            print(f"📊 {split}: {image_count} 张图片, {label_count} 个标签文件")
        else:
            print(f"⚠️  {split}: 目录不存在")
    
    # 步骤3: 开始训练
    print("\n📋 步骤3: 模型训练")
    print("=" * 30)
    
    # 检查是否已经有训练好的模型
    best_model_path = Path("anti_uav_rgbt_training/experiment/weights/best.pt")
    if best_model_path.exists():
        print(f"✅ 发现已训练的模型: {best_model_path}")
        print("跳过训练步骤")
    else:
        print("🔄 开始模型训练...")
        
        # 运行训练脚本
        if not run_command(
            "python train_anti_uav_rgbt.py",
            "模型训练"
        ):
            print("❌ 模型训练失败")
            return
    
    # 步骤4: 验证训练结果
    print("\n📋 步骤4: 验证训练结果")
    print("=" * 30)
    
    if best_model_path.exists():
        print(f"✅ 训练完成！最佳模型: {best_model_path}")
        
        # 显示训练结果目录
        results_dir = Path("anti_uav_rgbt_training/experiment")
        if results_dir.exists():
            print(f"📁 训练结果目录: {results_dir}")
            
            # 列出结果文件
            for item in results_dir.iterdir():
                if item.is_file():
                    print(f"   📄 {item.name}")
                elif item.is_dir():
                    print(f"   📁 {item.name}/")
                    if item.name == 'weights':
                        for weight_file in item.iterdir():
                            if weight_file.is_file():
                                size_mb = weight_file.stat().st_size / (1024 * 1024)
                                print(f"      📄 {weight_file.name} ({size_mb:.1f} MB)")
    else:
        print("❌ 未找到训练好的模型")
    
    print("\n" + "=" * 60)
    print("🎉 Anti-UAV-RGBT 训练流程完成！")
    
    print("\n🔧 使用训练好的模型:")
    print("   from ultralytics import YOLO")
    print("   model = YOLO('anti_uav_rgbt_training/experiment/weights/best.pt')")
    print("   results = model('path/to/image.jpg')")
    
    print("\n📊 数据集信息:")
    print("   - 多模态无人机检测数据集")
    print("   - 包含可见光和红外视频序列")
    print("   - 挑战场景: 快速运动、尺度变化、低分辨率等")
    print("   - 适用于无人机检测和跟踪任务")
    
    print("\n💡 优化建议:")
    print("   1. 尝试更大的模型 (yolo11s, yolo11m, yolo11l)")
    print("   2. 增加输入图像尺寸 (1024, 1280)")
    print("   3. 使用多模态融合 (可见光 + 红外)")
    print("   4. 调整数据增强策略")
    print("   5. 使用更大的批次大小 (如果 GPU 内存允许)")

if __name__ == "__main__":
    main() 