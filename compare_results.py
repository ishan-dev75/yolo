"""
Compare results between YOLO.pt and ONNX models
This script evaluates IoU (Intersection over Union) between detections from both models
and identifies differences in detections, confidence scores, and bounding boxes.
"""

import os
import json
import argparse
from datetime import datetime
import numpy as np


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes
    
    Args:
        box1: First bounding box dict with x1, y1, x2, y2
        box2: Second bounding box dict with x1, y1, x2, y2
    
    Returns:
        IoU value (0.0 to 1.0)
    """
    # Calculate intersection area
    x1_inter = max(box1['x1'], box2['x1'])
    y1_inter = max(box1['y1'], box2['y1'])
    x2_inter = min(box1['x2'], box2['x2'])
    y2_inter = min(box1['y2'], box2['y2'])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # Calculate union area
    box1_area = (box1['x2'] - box1['x1']) * (box1['y2'] - box1['y1'])
    box2_area = (box2['x2'] - box2['x1']) * (box2['y2'] - box2['y1'])
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def calculate_bbox_center(box):
    """Calculate center point of bounding box"""
    return {
        'x': (box['x1'] + box['x2']) / 2,
        'y': (box['y1'] + box['y2']) / 2
    }


def calculate_bbox_area(box):
    """Calculate area of bounding box"""
    return (box['x2'] - box['x1']) * (box['y2'] - box['y1'])


def find_matching_detections(detections1, detections2, iou_threshold=0.5):
    """
    Find matching detections between two sets based on IoU and class
    
    Args:
        detections1: List of detections from first model
        detections2: List of detections from second model
        iou_threshold: Minimum IoU to consider a match
    
    Returns:
        Tuple of (matched pairs, unmatched from detections1, unmatched from detections2)
    """
    matched = []
    used_indices_2 = set()
    
    # Sort by confidence (descending) for better matching
    sorted_detections1 = sorted(detections1, key=lambda x: x['confidence'], reverse=True)
    sorted_detections2 = sorted(detections2, key=lambda x: x['confidence'], reverse=True)
    
    for i, det1 in enumerate(sorted_detections1):
        best_match = None
        best_iou = 0.0
        best_idx = -1
        
        for j, det2 in enumerate(sorted_detections2):
            if j in used_indices_2:
                continue
            
            # Only match if same class
            if det1['class_id'] != det2['class_id']:
                continue
            
            # Calculate IoU
            iou = calculate_iou(det1['bbox'], det2['bbox'])
            
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_match = det2
                best_idx = j
        
        if best_match is not None:
            matched.append({
                'detection1': det1,
                'detection2': best_match,
                'iou': best_iou
            })
            used_indices_2.add(best_idx)
    
    # Find unmatched detections
    matched_indices_1 = {i for i, det1 in enumerate(sorted_detections1) 
                        if any(m['detection1'] == det1 for m in matched)}
    unmatched_1 = [det for i, det in enumerate(sorted_detections1) if i not in matched_indices_1]
    
    matched_indices_2 = {i for i, det2 in enumerate(sorted_detections2) 
                        if any(m['detection2'] == det2 for m in matched)}
    unmatched_2 = [det for i, det in enumerate(sorted_detections2) if i not in matched_indices_2]
    
    return matched, unmatched_1, unmatched_2


def compare_results(yolo_pt_results_path, onnx_results_path, output_dir, iou_threshold=0.5):
    """
    Compare results from YOLO.pt and ONNX models
    
    Args:
        yolo_pt_results_path: Path to YOLO.pt results JSON
        onnx_results_path: Path to ONNX results JSON
        output_dir: Directory to save comparison report
        iou_threshold: IoU threshold for matching detections
    """
    # Load results
    print(f"Loading YOLO.pt results from: {yolo_pt_results_path}")
    with open(yolo_pt_results_path, 'r') as f:
        yolo_pt_results = json.load(f)
    
    print(f"Loading ONNX results from: {onnx_results_path}")
    with open(onnx_results_path, 'r') as f:
        onnx_results = json.load(f)
    
    yolo_detections = yolo_pt_results['detections']
    onnx_detections = onnx_results['detections']
    
    print(f"\nYOLO.pt detections: {len(yolo_detections)}")
    print(f"ONNX detections: {len(onnx_detections)}")
    
    # Find matching detections
    print(f"\nFinding matching detections (IoU threshold: {iou_threshold})...")
    matched, unmatched_yolo, unmatched_onnx = find_matching_detections(
        yolo_detections, onnx_detections, iou_threshold
    )
    
    print(f"Matched detections: {len(matched)}")
    print(f"Unmatched in YOLO.pt: {len(unmatched_yolo)}")
    print(f"Unmatched in ONNX: {len(unmatched_onnx)}")
    
    # Analyze matched detections
    iou_scores = []
    confidence_diffs = []
    bbox_size_diffs = []
    bbox_center_diffs = []
    
    comparison_details = []
    
    for match in matched:
        det1 = match['detection1']
        det2 = match['detection2']
        iou = match['iou']
        
        iou_scores.append(iou)
        
        # Confidence difference
        conf_diff = det2['confidence'] - det1['confidence']
        confidence_diffs.append(conf_diff)
        
        # Bounding box size difference
        area1 = calculate_bbox_area(det1['bbox'])
        area2 = calculate_bbox_area(det2['bbox'])
        size_diff = abs(area2 - area1) / area1 if area1 > 0 else 0
        bbox_size_diffs.append(size_diff)
        
        # Bounding box center difference
        center1 = calculate_bbox_center(det1['bbox'])
        center2 = calculate_bbox_center(det2['bbox'])
        center_diff = np.sqrt((center2['x'] - center1['x'])**2 + (center2['y'] - center1['y'])**2)
        bbox_center_diffs.append(center_diff)
        
        comparison_details.append({
            'class_name': det1['class_name'],
            'class_id': det1['class_id'],
            'yolo_pt_confidence': det1['confidence'],
            'onnx_confidence': det2['confidence'],
            'confidence_diff': conf_diff,
            'iou': iou,
            'yolo_pt_bbox': det1['bbox'],
            'onnx_bbox': det2['bbox'],
            'bbox_size_diff_percent': size_diff * 100,
            'bbox_center_diff_pixels': center_diff
        })
    
    # Prepare comparison report
    report = {
        'comparison_timestamp': datetime.now().isoformat(),
        'yolo_pt_results_file': yolo_pt_results_path,
        'onnx_results_file': onnx_results_path,
        'iou_threshold': iou_threshold,
        'summary': {
            'total_yolo_pt_detections': len(yolo_detections),
            'total_onnx_detections': len(onnx_detections),
            'matched_detections': len(matched),
            'unmatched_yolo_pt': len(unmatched_yolo),
            'unmatched_onnx': len(unmatched_onnx),
            'match_rate': len(matched) / max(len(yolo_detections), len(onnx_detections)) * 100 if max(len(yolo_detections), len(onnx_detections)) > 0 else 0
        },
        'iou_statistics': {
            'mean': float(np.mean(iou_scores)) if iou_scores else 0.0,
            'median': float(np.median(iou_scores)) if iou_scores else 0.0,
            'min': float(np.min(iou_scores)) if iou_scores else 0.0,
            'max': float(np.max(iou_scores)) if iou_scores else 0.0,
            'std': float(np.std(iou_scores)) if iou_scores else 0.0
        },
        'confidence_statistics': {
            'mean_diff': float(np.mean(confidence_diffs)) if confidence_diffs else 0.0,
            'median_diff': float(np.median(confidence_diffs)) if confidence_diffs else 0.0,
            'min_diff': float(np.min(confidence_diffs)) if confidence_diffs else 0.0,
            'max_diff': float(np.max(confidence_diffs)) if confidence_diffs else 0.0,
            'std_diff': float(np.std(confidence_diffs)) if confidence_diffs else 0.0
        },
        'bbox_statistics': {
            'mean_size_diff_percent': float(np.mean(bbox_size_diffs) * 100) if bbox_size_diffs else 0.0,
            'mean_center_diff_pixels': float(np.mean(bbox_center_diffs)) if bbox_center_diffs else 0.0
        },
        'matched_detections': comparison_details,
        'unmatched_yolo_pt': unmatched_yolo,
        'unmatched_onnx': unmatched_onnx
    }
    
    # Save comparison report
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, 'comparison_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    print(f"Total YOLO.pt detections: {len(yolo_detections)}")
    print(f"Total ONNX detections: {len(onnx_detections)}")
    print(f"Matched detections: {len(matched)}")
    print(f"Match rate: {report['summary']['match_rate']:.2f}%")
    print(f"\nUnmatched in YOLO.pt: {len(unmatched_yolo)}")
    if unmatched_yolo:
        for det in unmatched_yolo:
            print(f"  - {det['class_name']} (confidence: {det['confidence']:.3f})")
    
    print(f"\nUnmatched in ONNX: {len(unmatched_onnx)}")
    if unmatched_onnx:
        for det in unmatched_onnx:
            print(f"  - {det['class_name']} (confidence: {det['confidence']:.3f})")
    
    print("\n" + "-"*70)
    print("IoU STATISTICS")
    print("-"*70)
    if iou_scores:
        print(f"Mean IoU: {report['iou_statistics']['mean']:.4f}")
        print(f"Median IoU: {report['iou_statistics']['median']:.4f}")
        print(f"Min IoU: {report['iou_statistics']['min']:.4f}")
        print(f"Max IoU: {report['iou_statistics']['max']:.4f}")
        print(f"Std IoU: {report['iou_statistics']['std']:.4f}")
    else:
        print("No matched detections to calculate IoU")
    
    print("\n" + "-"*70)
    print("CONFIDENCE DIFFERENCE STATISTICS")
    print("-"*70)
    if confidence_diffs:
        print(f"Mean confidence difference (ONNX - YOLO.pt): {report['confidence_statistics']['mean_diff']:.4f}")
        print(f"Median confidence difference: {report['confidence_statistics']['median_diff']:.4f}")
        print(f"Min difference: {report['confidence_statistics']['min_diff']:.4f}")
        print(f"Max difference: {report['confidence_statistics']['max_diff']:.4f}")
        print(f"Std difference: {report['confidence_statistics']['std_diff']:.4f}")
    
    print("\n" + "-"*70)
    print("BOUNDING BOX DIFFERENCE STATISTICS")
    print("-"*70)
    if bbox_size_diffs:
        print(f"Mean bbox size difference: {report['bbox_statistics']['mean_size_diff_percent']:.2f}%")
        print(f"Mean bbox center difference: {report['bbox_statistics']['mean_center_diff_pixels']:.2f} pixels")
    
    print("\n" + "-"*70)
    print("DETAILED MATCHED DETECTIONS")
    print("-"*70)
    for i, detail in enumerate(comparison_details, 1):
        print(f"\n{i}. {detail['class_name']} (class_id: {detail['class_id']})")
        print(f"   YOLO.pt confidence: {detail['yolo_pt_confidence']:.4f}")
        print(f"   ONNX confidence: {detail['onnx_confidence']:.4f}")
        print(f"   Confidence difference: {detail['confidence_diff']:+.4f}")
        print(f"   IoU: {detail['iou']:.4f}")
        print(f"   Bbox size difference: {detail['bbox_size_diff_percent']:.2f}%")
        print(f"   Bbox center difference: {detail['bbox_center_diff_pixels']:.2f} pixels")
    
    print(f"\n" + "="*70)
    print(f"Comparison report saved to: {report_path}")
    print("="*70)
    
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare YOLO.pt and ONNX detection results")
    parser.add_argument(
        "--yolo-pt-results",
        type=str,
        default="results/yolo_pt_results.json",
        help="Path to YOLO.pt results JSON (default: results/yolo_pt_results.json)"
    )
    parser.add_argument(
        "--onnx-results",
        type=str,
        default="results/onnx_results.json",
        help="Path to ONNX results JSON (default: results/onnx_results.json)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory for comparison report (default: results)"
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for matching detections (default: 0.5)"
    )
    
    args = parser.parse_args()
    
    try:
        report = compare_results(
            yolo_pt_results_path=args.yolo_pt_results,
            onnx_results_path=args.onnx_results,
            output_dir=args.output,
            iou_threshold=args.iou_threshold
        )
        print("\nComparison completed successfully!")
        return 0
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

