#!/usr/bin/env python3
"""
YOLO v11 数据集准备脚本
帮助您快速设置训练数据集
"""

import os
import shutil
import argparse
from pathlib import Path

def create_dataset_structure(base_path):
    """创建标准的数据集目录结构"""
    base_path = Path(base_path)
    
    # 创建目录结构
    directories = [
        base_path / "train" / "images",
        base_path / "train" / "labels",
        base_path / "val" / "images",
        base_path / "val" / "labels",
        base_path / "test" / "images",
        base_path / "test" / "labels"
    ]
    
    for dir_path in directories:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ 创建目录: {dir_path}")
    
    return base_path

def create_dataset_yaml(dataset_path, classes, output_file="dataset.yaml"):
    """创建数据集配置文件"""
    yaml_content = f"""# 数据集配置文件
# 自动生成于 {output_file}

# 数据集路径
path: {dataset_path.absolute()}  # 数据集根目录
train: train/images  # 训练图片路径 (相对于path)
val: val/images      # 验证图片路径 (相对于path)
test: test/images    # 测试图片路径 (可选)

# 类别数量和名称
nc: {len(classes)}  # 类别数量
names: {classes}  # 类别名称列表

# 数据增强配置
augment:
  hsv_h: 0.015  # HSV-Hue增强
  hsv_s: 0.7    # HSV-Saturation增强
  hsv_v: 0.4    # HSV-Value增强
  degrees: 0.0  # 旋转角度
  translate: 0.1 # 平移
  scale: 0.5    # 缩放
  shear: 0.0    # 剪切
  perspective: 0.0 # 透视变换
  flipud: 0.0   # 上下翻转
  fliplr: 0.5   # 左右翻转
  mosaic: 1.0   # Mosaic增强
  mixup: 0.0    # Mixup增强
"""
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"✅ 创建数据集配置文件: {output_file}")
    return output_file

def create_sample_label_file():
    """创建示例标注文件"""
    sample_content = """# YOLO格式标注文件示例
# 格式: class_id center_x center_y width height
# 所有坐标都是相对于图片尺寸的归一化值 (0-1)

# 示例1: 检测到一个人 (类别ID=0)
0 0.5 0.5 0.2 0.4

# 示例2: 检测到一辆车 (类别ID=1)
1 0.7 0.8 0.3 0.2

# 示例3: 检测到多个人
0 0.3 0.4 0.15 0.3
0 0.8 0.6 0.12 0.25
"""
    
    with open("sample_label.txt", 'w', encoding='utf-8') as f:
        f.write(sample_content)
    
    print("✅ 创建示例标注文件: sample_label.txt")

def main():
    parser = argparse.ArgumentParser(description="YOLO v11 数据集准备工具")
    parser.add_argument("--dataset-path", default="./dataset", help="数据集路径")
    parser.add_argument("--classes", nargs="+", default=["person", "car"], help="类别名称列表")
    parser.add_argument("--output-yaml", default="dataset.yaml", help="输出YAML文件名")
    
    args = parser.parse_args()
    
    print("🚀 YOLO v11 数据集准备工具")
    print("=" * 50)
    
    # 创建数据集目录结构
    dataset_path = create_dataset_structure(args.dataset_path)
    
    # 创建数据集配置文件
    yaml_file = create_dataset_yaml(dataset_path, args.classes, args.output_yaml)
    
    # 创建示例标注文件
    create_sample_label_file()
    
    print("\n" + "=" * 50)
    print("✅ 数据集准备完成！")
    print(f"📁 数据集路径: {dataset_path.absolute()}")
    print(f"📄 配置文件: {yaml_file}")
    print("\n📋 下一步操作:")
    print("1. 将您的图片放入 train/images/ 和 val/images/ 目录")
    print("2. 将对应的标注文件放入 train/labels/ 和 val/labels/ 目录")
    print("3. 修改 dataset.yaml 中的类别名称")
    print("4. 运行训练命令: yolo train model=yolo11n.pt data=dataset.yaml")
    
    print("\n📚 标注格式说明:")
    print("- 每个图片对应一个同名的 .txt 文件")
    print("- 格式: class_id center_x center_y width height")
    print("- 所有坐标都是归一化值 (0-1)")
    print("- 示例: 0 0.5 0.5 0.2 0.3")

if __name__ == "__main__":
    main() 