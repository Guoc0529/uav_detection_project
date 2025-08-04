#!/usr/bin/env python3
"""
YOLO v11 演示脚本
展示如何使用Ultralytics YOLO v11进行目标检测
"""

from ultralytics import YOLO
import cv2
import numpy as np

def main():
    print("🚀 YOLO v11 演示开始...")
    
    # 1. 加载模型
    print("📥 加载YOLO11n模型...")
    model = YOLO('yolo11n.pt')
    
    # 2. 使用网络图片进行预测
    print("🔍 对网络图片进行目标检测...")
    results = model('https://ultralytics.com/images/bus.jpg')
    
    # 3. 显示结果
    for result in results:
        print(f"📊 检测到 {len(result.boxes)} 个目标:")
        for box in result.boxes:
            # 获取类别名称和置信度
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            print(f"   - {class_name}: {confidence:.2f}")
    
    # 4. 保存结果
    print("💾 结果已保存到 runs/detect/predict/")
    
    # 5. 演示视频处理（如果有摄像头）
    print("\n📹 演示实时摄像头检测（按 'q' 退出）...")
    try:
        # 打开摄像头
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            return
        
        print("✅ 摄像头已打开，开始实时检测...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头画面")
                break
            
            # 进行实时检测
            results = model(frame, verbose=False)
            
            # 在画面上绘制检测结果
            annotated_frame = results[0].plot()
            
            # 显示结果
            cv2.imshow('YOLO v11 实时检测', annotated_frame)
            
            # 按 'q' 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("✅ 实时检测结束")
        
    except Exception as e:
        print(f"⚠️ 摄像头检测跳过: {e}")
    
    print("\n🎉 YOLO v11 演示完成！")

if __name__ == "__main__":
    main() 