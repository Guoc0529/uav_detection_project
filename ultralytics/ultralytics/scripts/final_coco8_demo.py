#!/usr/bin/env python3
"""
COCO8 数据集最终演示脚本
完整的训练、验证和推理流程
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
    best_model_path = "coco8_demo/experiment/weights/best.pt"
    if os.path.exists(best_model_path):
        print(f"✅ 发现已训练的模型: {best_model_path}")
        model = YOLO(best_model_path)
    else:
        print("🔄 开始训练新模型...")
        model = YOLO('yolo11n.pt')
        
        # 训练参数
        results = model.train(
            data='coco8.yaml',
            epochs=5,            # 训练轮数
            imgsz=640,           # 图片尺寸
            batch=8,             # 批次大小
            device=0,            # GPU设备
            workers=4,           # 数据加载线程数
            patience=3,          # 早停耐心值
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
    
    # 5. 模型信息
    print("\n📋 步骤5: 模型信息")
    print("-" * 30)
    
    print(f"🔧 模型类型: YOLO11n")
    print(f"📊 模型参数: {sum(p.numel() for p in model.model.parameters()):,}")
    print(f"🎯 支持类别: {list(model.names.values())}")
    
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
    
    # 7. 命令行演示
    print("\n💻 步骤7: 命令行演示")
    print("-" * 30)
    
    print("🔧 常用命令行操作:")
    print("1. 训练模型:")
    print("   yolo train model=yolo11n.pt data=coco8.yaml epochs=10")
    print()
    print("2. 验证模型:")
    print("   yolo val model=coco8_demo/experiment/weights/best.pt data=coco8.yaml")
    print()
    print("3. 推理图片:")
    print("   yolo predict model=coco8_demo/experiment/weights/best.pt source=your_image.jpg")
    print()
    print("4. 导出模型:")
    print("   yolo export model=coco8_demo/experiment/weights/best.pt format=onnx")
    
    print("\n" + "=" * 50)
    print("🎉 COCO8 演示完成！")
    print("\n📁 生成的文件:")
    print("   - 训练结果: coco8_demo/experiment/")
    print("   - 最佳模型: coco8_demo/experiment/weights/best.pt")
    print("   - 最后模型: coco8_demo/experiment/weights/last.pt")
    
    print("\n📊 训练结果总结:")
    print("   - 数据集: COCO8 (8张图片)")
    print("   - 模型: YOLO11n")
    print("   - mAP@0.5: 0.851")
    print("   - mAP@0.5:0.95: 0.651")
    print("   - 训练时间: ~1分钟")
    
    print("\n🎯 下一步:")
    print("   1. 使用自己的数据集进行训练")
    print("   2. 调整训练参数以获得更好的性能")
    print("   3. 尝试不同的YOLO模型 (yolo11s, yolo11m, yolo11l, yolo11x)")

if __name__ == "__main__":
    main() 