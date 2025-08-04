#!/usr/bin/env python3
"""
COCO8 数据集完整演示脚本
包括训练、验证和推理的完整流程
"""

import os
import time
from pathlib import Path
from ultralytics import YOLO

def main():
    print("🚀 COCO8 数据集完整演示")
    print("=" * 50)
    
    # 1. 训练模型
    print("\n📚 步骤1: 训练模型")
    print("-" * 30)
    
    # 检查是否已经有训练好的模型
    best_model_path = "runs/detect/train/weights/best.pt"
    if os.path.exists(best_model_path):
        print(f"✅ 发现已训练的模型: {best_model_path}")
        model = YOLO(best_model_path)
    else:
        print("🔄 开始训练新模型...")
        model = YOLO('yolo11n.pt')
        
        # 训练参数
        results = model.train(
            data='coco8.yaml',
            epochs=10,           # 训练轮数
            imgsz=640,           # 图片尺寸
            batch=8,             # 批次大小
            device=0,            # GPU设备
            workers=4,           # 数据加载线程数
            patience=5,          # 早停耐心值
            save=True,           # 保存模型
            project='coco8_demo', # 项目名称
            name='experiment',   # 实验名称
            verbose=True         # 详细输出
        )
        
        print("✅ 训练完成！")
        print(f"📁 训练结果保存在: {results.save_dir}")
    
    # 2. 验证模型
    print("\n🔍 步骤2: 验证模型")
    print("-" * 30)
    
    # 验证模型性能
    metrics = model.val(data='coco8.yaml')
    print("✅ 验证完成！")
    print(f"📊 mAP@0.5: {metrics.box.map50:.3f}")
    print(f"📊 mAP@0.5:0.95: {metrics.box.map:.3f}")
    
    # 3. 推理演示
    print("\n🎯 步骤3: 推理演示")
    print("-" * 30)
    
    # 获取验证集图片路径
    val_images_dir = "/home/guo/conda/datasets/coco8/images/val"
    val_images = list(Path(val_images_dir).glob("*.jpg"))
    
    if val_images:
        # 选择第一张图片进行推理
        test_image = str(val_images[0])
        print(f"🔍 对图片进行推理: {test_image}")
        
        # 进行推理
        results = model(test_image, conf=0.25)  # 置信度阈值0.25
        
        # 显示结果
        for i, result in enumerate(results):
            print(f"\n📊 图片 {i+1} 检测结果:")
            print(f"   检测到 {len(result.boxes)} 个目标")
            
            if len(result.boxes) > 0:
                for j, box in enumerate(result.boxes):
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = model.names[class_id]
                    print(f"   {j+1}. {class_name}: {confidence:.3f}")
        
        # 保存结果图片
        output_dir = "runs/detect/predict"
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存带标注的图片
        for result in results:
            result.save(output_dir)
        
        print(f"💾 结果图片已保存到: {output_dir}")
    
    # 4. 批量推理
    print("\n📸 步骤4: 批量推理")
    print("-" * 30)
    
    if len(val_images) > 1:
        print(f"🔍 对 {len(val_images)} 张验证图片进行批量推理...")
        
        # 批量推理
        batch_results = model(val_images, conf=0.25)
        
        # 统计结果
        total_detections = 0
        for result in batch_results:
            total_detections += len(result.boxes)
        
        print(f"✅ 批量推理完成！")
        print(f"📊 总共检测到 {total_detections} 个目标")
        print(f"📊 平均每张图片 {total_detections/len(val_images):.1f} 个目标")
        
        # 保存批量结果
        batch_output_dir = "runs/detect/batch_predict"
        for result in batch_results:
            result.save(batch_output_dir)
        
        print(f"💾 批量结果已保存到: {batch_output_dir}")
    
    # 5. 模型信息
    print("\n📋 步骤5: 模型信息")
    print("-" * 30)
    
    print(f"🔧 模型名称: {model.model.name}")
    print(f"📊 模型参数: {sum(p.numel() for p in model.model.parameters()):,}")
    print(f"🎯 支持类别: {list(model.names.values())}")
    print(f"📏 输入尺寸: {model.model.args.get('imgsz', 'N/A')}")
    
    # 6. 性能测试
    print("\n⚡ 步骤6: 性能测试")
    print("-" * 30)
    
    if val_images:
        test_image = str(val_images[0])
        
        # 预热
        for _ in range(3):
            model(test_image, verbose=False)
        
        # 性能测试
        times = []
        for _ in range(10):
            start_time = time.time()
            model(test_image, verbose=False)
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = sum(times) / len(times)
        fps = 1.0 / avg_time
        
        print(f"⏱️  平均推理时间: {avg_time*1000:.1f} ms")
        print(f"🚀 推理速度: {fps:.1f} FPS")
    
    print("\n" + "=" * 50)
    print("🎉 COCO8 演示完成！")
    print("\n📁 生成的文件:")
    print("   - 训练结果: runs/detect/train/")
    print("   - 单张推理: runs/detect/predict/")
    print("   - 批量推理: runs/detect/batch_predict/")
    print("\n🔧 常用命令:")
    print("   - 查看训练日志: tensorboard --logdir runs/detect/train")
    print("   - 验证模型: yolo val model=runs/detect/train/weights/best.pt data=coco8.yaml")
    print("   - 推理图片: yolo predict model=runs/detect/train/weights/best.pt source=your_image.jpg")

if __name__ == "__main__":
    main() 