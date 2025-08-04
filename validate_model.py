import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO
from tqdm import tqdm

def run_validation(weights_path, source_video, output_dir):
    """
    使用训练好的YOLO模型对视频进行验证，并保存结果。

    Args:
        weights_path (str): 训练好的模型权重文件路径 (.pt)。
        source_video (str): 要验证的源视频文件路径。
        output_dir (str): 保存结果视频的目录。
    """
    # 确保路径是 Path 对象
    weights_path = Path(weights_path)
    source_video = Path(source_video)
    output_dir = Path(output_dir)

    # 检查输入文件是否存在
    if not weights_path.exists():
        print(f"❌ 错误: 找不到权重文件 -> {weights_path}")
        return
    if not source_video.exists():
        print(f"❌ 错误: 找不到源视频 -> {source_video}")
        return

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 定义输出视频的路径
    output_video_path = output_dir / f"{source_video.stem}_predicted.mp4"

    print("=" * 50)
    print(f"🚀 开始验证...")
    print(f"   - 模型: {weights_path}")
    print(f"   - 视频: {source_video}")
    print(f"   - 输出: {output_video_path}")
    print("=" * 50)

    # 1. 加载训练好的模型
    model = YOLO(weights_path)

    # 2. 准备视频读写
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        print("❌ 错误: 无法打开视频文件。")
        return
        
    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 定义视频编码器并创建 VideoWriter 对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (frame_width, frame_height))

    # 3. 逐帧进行预测并写入新视频
    # 使用 stream=True 进行高效的逐帧处理
    results_generator = model.predict(source=source_video, stream=True, verbose=False)

    with tqdm(total=total_frames, desc="处理帧") as pbar:
        for result in results_generator:
            # result.plot() 会返回一个带有标注框的帧图像 (NumPy array)
            annotated_frame = result.plot()
            
            # 将处理后的帧写入视频
            writer.write(annotated_frame)
            pbar.update(1)

    # 4. 释放资源
    cap.release()
    writer.release()

    print(f"\n✅ 验证完成！")
    print(f"🎥 结果已保存至: {output_video_path.resolve()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="使用训练好的YOLO模型验证视频效果")
    parser.add_argument(
        '--weights', 
        type=str, 
        required=True, 
        help="训练好的模型权重文件 (.pt) 的路径"
    )
    parser.add_argument(
        '--source', 
        type=str, 
        required=True, 
        help="要进行验证的源视频文件路径"
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default='inference_results', 
        help="保存带有标注结果的视频的目录"
    )
    
    args = parser.parse_args()
    
    run_validation(args.weights, args.source, args.output)