#!/usr/bin/env python3
"""
UAV Detection Project - 启动脚本
(最终版：移除权重检查，依赖YOLO自动下载)
"""

import os
import sys
import subprocess
import yaml
from pathlib import Path

def load_config():
    """加载项目配置"""
    config_path = Path(__file__).parent / 'project_config.yaml'
    if not config_path.exists():
        print(f"❌ 错误: 找不到配置文件 'project_config.yaml'")
        sys.exit(1)
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def run_command(command, description, cwd=None):
    """运行命令并实时打印输出"""
    print(f"\n🔄 {description}")
    print(f"💻 执行命令: {' '.join(command)}")
    print("-" * 50)
    
    try:
        process = subprocess.Popen(
            command, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT, 
            text=True,
            encoding='utf-8',
            errors='replace',
            cwd=cwd
        )
        
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                print(output.strip())
        
        rc = process.poll()
        if rc == 0:
            print("✅ 命令执行成功")
            return True
        else:
            print(f"❌ 命令执行失败，退出代码: {rc}")
            return False

    except Exception as e:
        print(f"❌ 命令执行时发生意外错误: {e}")
        return False

def check_environment():
    """检查环境"""
    print("🔍 检查环境...")
    try:
        import torch
        import ultralytics
        print(f"✅ Python 环境正常")
        print(f"   - PyTorch: {torch.__version__}")
        print(f"   - Ultralytics: {ultralytics.__version__}")
    except ImportError as e:
        print(f"❌ 环境检查失败: {e}")
        return False
    
    if torch.cuda.is_available():
        print(f"✅ GPU 可用: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  GPU 不可用，将使用 CPU")
    
    return True

def main():
    """主函数"""
    print("🚀 UAV Detection Project - 启动训练")
    print("=" * 60)
    
    config = load_config()
    print(f"📋 项目: {config['project_name']}")
    
    if not check_environment():
        print("❌ 环境检查失败，停止执行")
        return
    
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    print(f"📁 工作目录: {os.getcwd()}")
    
    # 步骤1: 检查YOLO格式的数据集
    print("\n📋 步骤1: 检查YOLO格式的数据集")
    print("=" * 30)
    
    yolo_dataset_path = Path(config['dataset']['yolo_path'])
    data_yaml_path = yolo_dataset_path / 'data.yaml'

    if not data_yaml_path.exists():
        print(f"❌ 错误: 在YOLO数据集中找不到核心配置文件 data.yaml")
        print(f"   检查路径: {data_yaml_path}")
        return

    print(f"✅ 成功找到YOLO数据集配置文件: {data_yaml_path}")
    
    # ================================================================= #
    # === 关键改动：已完全移除“步骤2: 检查模型权重”的整个代码块 === #
    # ================================================================= #
    
    # 步骤2: 开始训练
    print("\n📋 步骤2: 开始训练")
    print("=" * 30)
    
    results_dir = Path(config['training']['project']) / config['training']['name']
    best_model_path = results_dir / 'weights/best.pt'
    
    if best_model_path.exists():
        print(f"✅ 发现已训练的模型: {best_model_path}")
        print("   跳过训练步骤。")
    else:
        print("🔄 准备开始模型训练...")
        
        cmd = [
            'yolo', 'train',
            'model=' + config['model']['pretrained_weights'], # 这里会是 'yolo11n.pt'
            'data=' + str(data_yaml_path),
            'epochs=' + str(config['training']['epochs']),
            'batch=' + str(config['model']['batch_size']),
            'imgsz=' + str(config['model']['input_size']),
            'project=' + config['training']['project'],
            'name=' + config['training']['name']
        ]
        
        if not run_command(cmd, "模型训练"):
            print("❌ 模型训练失败")
            return

    # 步骤3: 验证结果
    print("\n📋 步骤3: 验证结果")
    print("=" * 30)
    
    if best_model_path.exists():
        print(f"✅ 训练完成！最佳模型: {best_model_path.resolve()}")
        print(f"📁 训练结果目录: {results_dir.resolve()}")
    else:
        print("❌ 未找到训练好的模型")
    
    print("\n" + "=" * 60)
    print("🎉 UAV Detection Project 训练流程完成！")

if __name__ == "__main__":
    main()