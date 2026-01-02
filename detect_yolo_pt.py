"""
Object Detection using YOLO.pt model
This script runs object detection on an image using a YOLO.pt model from the model folder
and saves the results in the results folder.
"""

import os
import argparse
from ultralytics import YOLO
import json
from datetime import datetime


def detect_objects_yolo_pt(model_path, image_path, output_dir, conf_threshold=0.25):
    """
    Run object detection on an image using YOLO.pt model
    
    Args:
        model_path: Path to the YOLO.pt model file
        image_path: Path to the input image
        output_dir: Directory to save results
        conf_threshold: Confidence threshold for detections
    
    Returns:
        Dictionary containing detection results
    """
    # Validate paths
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading YOLO model from: {model_path}")
    # Load the YOLO model
    model = YOLO(model_path)
    
    print(f"Running inference on image: {image_path}")
    # Run inference
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=True,
        project=output_dir,
        name="yolo_pt_detections",
        exist_ok=True
    )
    
    # Extract detection information
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            detection = {
                "class_id": int(box.cls[0]),
                "class_name": model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": {
                    "x1": float(box.xyxy[0][0]),
                    "y1": float(box.xyxy[0][1]),
                    "x2": float(box.xyxy[0][2]),
                    "y2": float(box.xyxy[0][3])
                }
            }
            detections.append(detection)
    
    # Prepare results dictionary
    results_dict = {
        "model_type": "YOLO.pt",
        "model_path": model_path,
        "image_path": image_path,
        "timestamp": datetime.now().isoformat(),
        "total_detections": len(detections),
        "detections": detections
    }
    
    # Save results as JSON
    json_output_path = os.path.join(output_dir, "yolo_pt_results.json")
    with open(json_output_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print(f"\nDetection Results:")
    print(f"Total detections: {len(detections)}")
    print(f"Results saved to: {json_output_path}")
    print(f"Annotated image saved to: {os.path.join(output_dir, 'yolo_pt_detections')}")
    
    # Print detection summary
    if detections:
        print("\nDetections:")
        for i, det in enumerate(detections, 1):
            print(f"  {i}. {det['class_name']} (confidence: {det['confidence']:.2f})")
    
    return results_dict


def main():
    parser = argparse.ArgumentParser(description="Run object detection using YOLO.pt model")
    parser.add_argument(
        "--model",
        type=str,
        default="model/yolo11n.pt",
        help="Path to YOLO.pt model file (default: model/yolo11n.pt)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default="images/image.png",
        help="Path to input image (default: images/image.png)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory for results (default: results)"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)"
    )
    
    args = parser.parse_args()
    
    try:
        results = detect_objects_yolo_pt(
            model_path=args.model,
            image_path=args.image,
            output_dir=args.output,
            conf_threshold=args.conf
        )
        print("\n✓ Object detection completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

