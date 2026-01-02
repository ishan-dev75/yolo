# YOLO Assessment - Object Detection Comparison

This project compares object detection results between YOLO.pt and ONNX models.

## Setup Instructions

### Step 1: Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Project Structure

- `requirements.txt` - Python dependencies
- `detect_yolo_pt.py` - Object detection using YOLO.pt model
- `convert_to_onnx.py` - Convert YOLO.pt to ONNX format
- `detect_onnx.py` - Object detection using ONNX model
- `compare_results.py` - Compare results from both models
- `main.py` - Main script to run all steps

## Usage

1. Place your input image in the project directory or specify the path
2. Run the main script:
   ```bash
   python main.py --image path/to/your/image.jpg
   ```

Or run individual steps:
- `python detect_yolo_pt.py --image path/to/image.jpg`
- `python convert_to_onnx.py --model yolov8n.pt`
- `python detect_onnx.py --image path/to/image.jpg --model model.onnx`
- `python compare_results.py`

