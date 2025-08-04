#!/usr/bin/env python3
"""
Anti-UAV-RGBT 数据集预处理脚本
将视频序列和 JSON 标注转换为 YOLO 格式
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm

def extract_frames_from_video(video_path, output_dir, frame_interval=1):
    """从视频中提取帧"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return []
    
    frames = []
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            frame_filename = f"{saved_count:06d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            frames.append(frame_filename)
            saved_count += 1
            
        frame_count += 1
    
    cap.release()
    return frames

def parse_bbox_annotations(json_path, video_width, video_height):
    """解析边界框标注"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # 获取存在标记
    exist = data.get('exist', [])
    
    # 获取边界框数据
    bbox_data = data.get('bbox', [])
    
    annotations = []
    for frame_idx, (exists, bbox) in enumerate(zip(exist, bbox_data)):
        if exists == 1 and bbox:  # 目标存在且有边界框
            # 边界框格式: [x, y, width, height]
            x, y, w, h = bbox
            
            # 转换为 YOLO 格式 (归一化坐标)
            x_center = (x + w / 2) / video_width
            y_center = (y + h / 2) / video_height
            width_norm = w / video_width
            height_norm = h / video_height
            
            # 确保坐标在 [0, 1] 范围内
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width_norm = max(0, min(1, width_norm))
            height_norm = max(0, min(1, height_norm))
            
            annotations.append({
                'frame_idx': frame_idx,
                'bbox': [x_center, y_center, width_norm, height_norm]
            })
    
    return annotations

def convert_to_yolo_format(dataset_root, output_root, frame_interval=1):
    """将 Anti-UAV-RGBT 数据集转换为 YOLO 格式"""
    
    dataset_path = Path(dataset_root)
    output_path = Path(output_root)
    
    # 创建输出目录
    for split in ['train', 'val', 'test']:
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # 处理每个分割
    for split in ['train', 'val', 'test']:
        split_path = dataset_path / split
        if not split_path.exists():
            print(f"⚠️  跳过不存在的分割: {split}")
            continue
            
        print(f"\n🔄 处理 {split} 分割...")
        
        # 获取所有序列目录
        sequences = [d for d in split_path.iterdir() if d.is_dir()]
        
        for seq_dir in tqdm(sequences, desc=f"处理 {split} 序列"):
            seq_name = seq_dir.name
            
            # 检查是否有视频文件
            visible_video = seq_dir / 'visible.mp4'
            infrared_video = seq_dir / 'infrared.mp4'
            visible_json = seq_dir / 'visible.json'
            infrared_json = seq_dir / 'infrared.json'
            
            if not visible_video.exists():
                print(f"⚠️  跳过缺少可见光视频的序列: {seq_name}")
                continue
            
            # 提取可见光视频帧
            frames_output_dir = output_path / split / 'images' / seq_name
            frames_output_dir.mkdir(parents=True, exist_ok=True)
            
            frames = extract_frames_from_video(
                str(visible_video), 
                str(frames_output_dir), 
                frame_interval
            )
            
            if not frames:
                print(f"⚠️  无法从视频提取帧: {seq_name}")
                continue
            
            # 获取视频尺寸
            cap = cv2.VideoCapture(str(visible_video))
            video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            
            # 解析标注
            if visible_json.exists():
                annotations = parse_bbox_annotations(
                    str(visible_json), video_width, video_height
                )
            else:
                annotations = []
            
            # 创建标签文件
            labels_output_dir = output_path / split / 'labels' / seq_name
            labels_output_dir.mkdir(parents=True, exist_ok=True)
            
            # 为每一帧创建标签文件
            for frame_idx, frame_name in enumerate(frames):
                label_filename = frame_name.replace('.jpg', '.txt')
                label_path = labels_output_dir / label_filename
                
                # 找到对应帧的标注
                frame_annotations = [
                    ann for ann in annotations 
                    if ann['frame_idx'] == frame_idx
                ]
                
                # 写入 YOLO 格式标签
                with open(label_path, 'w') as f:
                    for ann in frame_annotations:
                        bbox = ann['bbox']
                        # YOLO 格式: class_id x_center y_center width height
                        f.write(f"0 {' '.join(map(str, bbox))}\n")
    
    print(f"\n✅ 数据集转换完成！")
    print(f"📁 输出目录: {output_path}")
    
    # 统计信息
    for split in ['train', 'val', 'test']:
        images_dir = output_path / split / 'images'
        labels_dir = output_path / split / 'labels'
        
        if images_dir.exists():
            image_count = sum(len(list(d.iterdir())) for d in images_dir.iterdir() if d.is_dir())
            label_count = sum(len(list(d.iterdir())) for d in labels_dir.iterdir() if d.is_dir())
            print(f"📊 {split}: {image_count} 张图片, {label_count} 个标签文件")

def main():
    parser = argparse.ArgumentParser(description='Anti-UAV-RGBT 数据集预处理')
    parser.add_argument('--dataset_root', type=str, default='datasets/Anti-UAV-RGBT',
                        help='数据集根目录')
    parser.add_argument('--output_root', type=str, default='datasets/Anti-UAV-RGBT-yolo',
                        help='输出目录')
    parser.add_argument('--frame_interval', type=int, default=1,
                        help='帧提取间隔')
    
    args = parser.parse_args()
    
    print("🚀 Anti-UAV-RGBT 数据集预处理")
    print("=" * 50)
    print(f"📁 数据集路径: {args.dataset_root}")
    print(f"📁 输出路径: {args.output_root}")
    print(f"🔄 帧间隔: {args.frame_interval}")
    
    convert_to_yolo_format(args.dataset_root, args.output_root, args.frame_interval)

if __name__ == "__main__":
    main() 