"""
Object Detection using ONNX model
This script runs object detection on an image using an ONNX model from the model folder
and saves the results in the results folder.
"""

import os
import argparse
import json
import numpy as np
import cv2
from datetime import datetime
import onnxruntime as ort
from pathlib import Path


# COCO class names (YOLO uses COCO dataset)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def preprocess_image(image_path, imgsz=640):
    """
    Preprocess image for ONNX model inference using letterbox (maintains aspect ratio)
    
    Args:
        image_path: Path to input image
        imgsz: Target image size
    
    Returns:
        Preprocessed image array, original image, scale factors, and padding
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from: {image_path}")
    
    original_img = img.copy()
    original_shape = img.shape[:2]  # (height, width)
    h, w = original_shape
    
    # Calculate scale to fit image in imgsz x imgsz while maintaining aspect ratio
    scale = min(imgsz / h, imgsz / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create padded image
    img_padded = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)  # Gray padding
    top = (imgsz - new_h) // 2
    left = (imgsz - new_w) // 2
    img_padded[top:top+new_h, left:left+new_w] = img_resized
    
    # Normalize to [0, 1] and convert to float32
    img_normalized = img_padded.astype(np.float32) / 255.0
    
    # Convert to NCHW format (batch, channels, height, width)
    img_transposed = np.transpose(img_normalized, (2, 0, 1))
    img_batch = np.expand_dims(img_transposed, axis=0)
    
    # Return scale factors and padding for postprocessing
    scale_factor = scale
    pad_top = top
    pad_left = left
    
    return img_batch, original_img, original_shape, scale_factor, pad_top, pad_left


def postprocess_output(output, original_shape, imgsz=640, scale_factor=1.0, pad_top=0, pad_left=0, conf_threshold=0.25, iou_threshold=0.45):
    """
    Postprocess ONNX model output to get bounding boxes
    
    Args:
        output: Raw model output (shape: (1, 84, 8400) for YOLO11)
        original_shape: Original image shape (height, width)
        imgsz: Model input size
        scale_factor: Scale factor used in preprocessing
        pad_top: Top padding used in preprocessing
        pad_left: Left padding used in preprocessing
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
    
    Returns:
        List of detections
    """
    # YOLO11 output format: (1, 84, 8400)
    # 84 = 4 (bbox: x_center, y_center, width, height) + 80 (class scores)
    # 8400 = number of anchor boxes
    output = output[0]  # Remove batch dimension, shape: (84, 8400)
    output = output.transpose(1, 0)  # Transpose to (8400, 84) for easier processing
    
    detections = []
    h_orig, w_orig = original_shape
    
    for pred in output:
        # Extract bounding box (center_x, y_center, width, height) in model input coordinates
        x_center, y_center, width, height = pred[:4]
        
        # Remove padding offset
        x_center = x_center - pad_left
        y_center = y_center - pad_top
        
        # Scale back to original image coordinates
        x_center = x_center / scale_factor
        y_center = y_center / scale_factor
        width = width / scale_factor
        height = height / scale_factor
        
        # Convert to top-left coordinates
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        
        # Clip to image boundaries
        x1 = max(0, min(x1, w_orig))
        y1 = max(0, min(y1, h_orig))
        x2 = max(0, min(x2, w_orig))
        y2 = max(0, min(y2, h_orig))
        
        # Skip invalid boxes
        if x2 <= x1 or y2 <= y1:
            continue
        
        # Get class scores (skip bbox coordinates)
        class_scores = pred[4:]
        class_id = np.argmax(class_scores)
        confidence = float(class_scores[class_id])
        
        # Filter by confidence threshold
        if confidence < conf_threshold:
            continue
        
        detection = {
            "class_id": int(class_id),
            "class_name": COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"class_{class_id}",
            "confidence": confidence,
            "bbox": {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2)
            }
        }
        detections.append(detection)
    
    # Apply Non-Maximum Suppression (NMS) - sort by confidence first
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    detections = apply_nms(detections, iou_threshold)
    
    return detections


def apply_nms(detections, iou_threshold=0.45):
    """
    Apply Non-Maximum Suppression to remove overlapping boxes
    
    Args:
        detections: List of detections
        iou_threshold: IoU threshold for NMS
    
    Returns:
        Filtered detections
    """
    if len(detections) == 0:
        return detections
    
    # Sort by confidence (descending)
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    # Calculate IoU and remove overlapping boxes
    filtered = []
    while detections:
        # Take the highest confidence detection
        best = detections.pop(0)
        filtered.append(best)
        
        # Remove overlapping detections
        detections = [
            det for det in detections
            if calculate_iou(best['bbox'], det['bbox']) < iou_threshold
        ]
    
    return filtered


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes
    
    Args:
        box1: First bounding box dict with x1, y1, x2, y2
        box2: Second bounding box dict with x1, y1, x2, y2
    
    Returns:
        IoU value
    """
    # Calculate intersection
    x1_inter = max(box1['x1'], box2['x1'])
    y1_inter = max(box1['y1'], box2['y1'])
    x2_inter = min(box1['x2'], box2['x2'])
    y2_inter = min(box1['y2'], box2['y2'])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # Calculate union
    box1_area = (box1['x2'] - box1['x1']) * (box1['y2'] - box1['y1'])
    box2_area = (box2['x2'] - box2['x1']) * (box2['y2'] - box2['y1'])
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def draw_boxes(image, detections):
    """
    Draw bounding boxes on image
    
    Args:
        image: OpenCV image
        detections: List of detections
    
    Returns:
        Annotated image
    """
    annotated = image.copy()
    
    for det in detections:
        bbox = det['bbox']
        x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
        
        # Draw rectangle
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        label = f"{det['class_name']}: {det['confidence']:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - text_height - 10), (x1 + text_width, y1), (0, 255, 0), -1)
        cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return annotated


def detect_objects_onnx(model_path, image_path, output_dir, conf_threshold=0.25, imgsz=640):
    """
    Run object detection on an image using ONNX model
    
    Args:
        model_path: Path to the ONNX model file
        image_path: Path to the input image
        output_dir: Directory to save results
        conf_threshold: Confidence threshold for detections
        imgsz: Input image size for model
    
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
    
    print(f"Loading ONNX model from: {model_path}")
    # Create ONNX Runtime session
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    # Get input and output names
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    print(f"Model input: {input_name}, output: {output_name}")
    
    print(f"Preprocessing image: {image_path}")
    # Preprocess image
    img_batch, original_img, original_shape, scale_factor, pad_top, pad_left = preprocess_image(image_path, imgsz)
    
    print(f"Running inference...")
    # Run inference
    outputs = session.run([output_name], {input_name: img_batch})
    
    print(f"Postprocessing results...")
    # Postprocess output
    detections = postprocess_output(
        outputs[0], original_shape, imgsz, 
        scale_factor, pad_top, pad_left, 
        conf_threshold
    )
    
    # Draw boxes on image
    annotated_img = draw_boxes(original_img, detections)
    
    # Save annotated image
    output_image_dir = os.path.join(output_dir, "onnx_detections")
    os.makedirs(output_image_dir, exist_ok=True)
    output_image_path = os.path.join(output_image_dir, "image.jpg")
    cv2.imwrite(output_image_path, annotated_img)
    
    # Prepare results dictionary
    results_dict = {
        "model_type": "ONNX",
        "model_path": model_path,
        "image_path": image_path,
        "timestamp": datetime.now().isoformat(),
        "total_detections": len(detections),
        "detections": detections
    }
    
    # Save results as JSON
    json_output_path = os.path.join(output_dir, "onnx_results.json")
    with open(json_output_path, 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print(f"\nDetection Results:")
    print(f"Total detections: {len(detections)}")
    print(f"Results saved to: {json_output_path}")
    print(f"Annotated image saved to: {output_image_path}")
    
    # Print detection summary
    if detections:
        print("\nDetections:")
        for i, det in enumerate(detections, 1):
            print(f"  {i}. {det['class_name']} (confidence: {det['confidence']:.2f})")
    
    return results_dict


def main():
    parser = argparse.ArgumentParser(description="Run object detection using ONNX model")
    parser.add_argument(
        "--model",
        type=str,
        default="model/yolo11n.onnx",
        help="Path to ONNX model file (default: model/yolo11n.onnx)"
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
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size (default: 640)"
    )
    
    args = parser.parse_args()
    
    try:
        results = detect_objects_onnx(
            model_path=args.model,
            image_path=args.image,
            output_dir=args.output,
            conf_threshold=args.conf,
            imgsz=args.imgsz
        )
        print("\nObject detection completed successfully!")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

