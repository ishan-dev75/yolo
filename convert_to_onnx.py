"""
Convert YOLO.pt model to ONNX format
This script converts a YOLO.pt model to ONNX format and saves it in the model folder.
"""

import os
import argparse
from ultralytics import YOLO
from pathlib import Path


def convert_yolo_to_onnx(model_path, output_dir=None, imgsz=640, simplify=True):
    """
    Convert YOLO.pt model to ONNX format
    
    Args:
        model_path: Path to the YOLO.pt model file
        output_dir: Directory to save the ONNX model (default: same as model directory)
        imgsz: Image size for export (default: 640)
        simplify: Whether to simplify the ONNX model (default: True)
    
    Returns:
        Path to the converted ONNX model
    """
    # Validate model path
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Determine output directory
    if output_dir is None:
        output_dir = os.path.dirname(model_path)
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading YOLO model from: {model_path}")
    # Load the YOLO model
    model = YOLO(model_path)
    
    # Get model name without extension
    model_name = Path(model_path).stem
    
    # Export to ONNX
    print(f"Converting model to ONNX format...")
    print(f"Image size: {imgsz}x{imgsz}")
    print(f"Simplify: {simplify}")
    
    try:
        # Export model to ONNX
        onnx_path = model.export(
            format='onnx',
            imgsz=imgsz,
            simplify=simplify,
            opset=12  # ONNX opset version
        )
        
        # Move to output directory if specified
        if output_dir != os.path.dirname(onnx_path):
            import shutil
            output_path = os.path.join(output_dir, os.path.basename(onnx_path))
            shutil.move(onnx_path, output_path)
            onnx_path = output_path
        
        print(f"\n✓ Model converted successfully!")
        print(f"ONNX model saved to: {onnx_path}")
        
        # Get file size
        file_size = os.path.getsize(onnx_path) / (1024 * 1024)  # Size in MB
        print(f"ONNX model size: {file_size:.2f} MB")
        
        return onnx_path
        
    except Exception as e:
        print(f"\n✗ Error during conversion: {str(e)}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Convert YOLO.pt model to ONNX format")
    parser.add_argument(
        "--model",
        type=str,
        default="model/yolo11n.pt",
        help="Path to YOLO.pt model file (default: model/yolo11n.pt)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for ONNX model (default: same as model directory)"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for export (default: 640)"
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable ONNX model simplification"
    )
    
    args = parser.parse_args()
    
    try:
        onnx_path = convert_yolo_to_onnx(
            model_path=args.model,
            output_dir=args.output,
            imgsz=args.imgsz,
            simplify=not args.no_simplify
        )
        print(f"\n✓ Conversion completed successfully!")
        print(f"ONNX model: {onnx_path}")
        return 0
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit(main())

