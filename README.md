## Overview
Computer vision solution for automated defect detection in manufacturing. Identifies and classifies defects with precise localization, confidence scores, and severity assessment.

## Features
-  **Defect Detection**: Detects scratches, misalignment, missing components
-  **Precise Localization**: Bounding boxes with pixel coordinates
-  **Classification**: Multi-class defect type identification
-  **Confidence Scores**: Prediction confidence for each detection
-  **Pixel Coordinates**: Exact (x, y) center positions
-  **Severity Assessment**: Low/Medium/High severity classification
-  **JSON Reports**: Detailed structured output
-  **Visual Overlay**: Annotated images with color-coded boxes

## Defect Types

| Label | Type | Description | Color |
|-------|------|-------------|-------|
| 1 | Scratch | Surface scratches and marks | Red |
| 2 | Misalignment | Component positioning errors | Green |
| 3 | Missing Component | Absent or incomplete parts | Blue |

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- PyTorch 2.0+
- OpenCV
- torchvision

## Quick Start

### 1. Setup Data Structure
```bash
python scripts/create_sample_data.py
```

This creates:
```
data/
├── defect_images/       # Images with defects
├── defect_free/         # Defect-free samples
└── annotations.json     # Bounding box annotations
```

### 2. Add Your Images
Place your images in:
- `data/defect_images/` - Images containing defects
- `data/defect_free/` - Clean images for comparison

### 3. Create Annotations
Edit `data/annotations.json`:

```json
{
  "sample_001": {
    "boxes": [[x1, y1, x2, y2], ...],
    "labels": [1, 2, 3],
    "defect_types": ["scratch", "misalignment", "missing_component"]
  }
}
```

**Label Mapping:**
- 1 = Scratch
- 2 = Misalignment
- 3 = Missing Component

### 4. Train Model (Optional)
```bash
python scripts/train_model.py \
    --image_dir data/defect_images \
    --annotation_file data/annotations.json \
    --epochs 20 \
    --batch_size 4
```

### 5. Analyze Images

**With trained model:**
```bash
python scripts/analyze_image.py \
    --image sample.jpg \
    --checkpoint checkpoints/defect_detector_epoch_20.pth \
    --output result.jpg \
    --threshold 0.5
```

**Demo mode (no checkpoint):**
```bash
python scripts/analyze_image.py \
    --image sample.jpg \
    --output result.jpg
```

## Output Format

### Visualized Image
Annotated image with:
- Colored bounding boxes
- Defect type labels
- Confidence scores
- Center point markers
- Severity indicators

### JSON Report
```json
{
  "timestamp": "2026-01-08 16:30:00",
  "total_defects": 3,
  "defects_by_type": {
    "scratch": 2,
    "missing_component": 1
  },
  "defects_by_severity": {
    "low": 0,
    "medium": 2,
    "high": 1
  },
  "average_confidence": 0.823,
  "detailed_defects": [
    {
      "defect_id": 1,
      "type": "scratch",
      "confidence": 0.87,
      "bounding_box": {
        "x1": 120.5,
        "y1": 85.3,
        "x2": 145.2,
        "y2": 102.8
      },
      "center": {
        "x": 132.85,
        "y": 94.05
      },
      "severity": "medium",
      "area": 431.25
    }
  ]
}
```

## Architecture

### Model
- **Base**: Faster R-CNN with ResNet-50-FPN backbone
- **Detector Head**: Custom predictor for 4 classes (background + 3 defects)
- **Input Size**: 800x800 pixels
- **Output**: Bounding boxes, class labels, confidence scores

### Preprocessing Pipeline
1. Image loading and RGB conversion
2. Normalization (ImageNet statistics)
3. Optional enhancement (CLAHE, denoising)
4. Tensor conversion

### Severity Assessment
Based on confidence scores:
- **Low**: 0.5 - 0.7
- **Medium**: 0.7 - 0.85
- **High**: 0.85 - 1.0

## Project Structure

```
task2_defect_detection/
├── models/
│   ├── __init__.py
│   └── defect_detector.py     # Main detector class
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py       # Image preprocessing
│   └── visualization.py       # Result visualization
├── scripts/
│   ├── analyze_image.py       # Main analysis script
│   ├── train_model.py         # Training script
│   └── create_sample_data.py  # Setup helper
├── data/
│   ├── defect_images/         # Training images
│   ├── defect_free/           # Clean samples
│   └── annotations.json       # Annotations
├── checkpoints/               # Model weights
├── requirements.txt
└── README.md
```

## Example Usage

### Scenario 1: PCB Inspection
```bash
# Analyze PCB for defects
python scripts/analyze_image.py \
    --image pcb_board.jpg \
    --checkpoint checkpoints/pcb_model.pth \
    --threshold 0.6
```

### Scenario 2: Fabric Quality Check
```bash
# Check fabric for scratches and tears
python scripts/analyze_image.py \
    --image fabric_sample.jpg \
    --checkpoint checkpoints/fabric_model.pth \
    --threshold 0.5
```

### Scenario 3: Batch Processing
```python
from models.defect_detector import DefectDetector
from utils.preprocessing import DefectPreprocessor
from utils.visualization import create_defect_report
import os

detector = DefectDetector()
detector.load_model('checkpoints/model.pth')
preprocessor = DefectPreprocessor()

for image_file in os.listdir('batch_images/'):
    image_tensor, _ = preprocessor.preprocess_image(f'batch_images/{image_file}')
    predictions = detector.predict(image_tensor)
    defects = detector.analyze_defects(predictions)
    create_defect_report(defects, f'reports/{image_file}.json')
```

## Performance Metrics

| Metric | Target | Notes |
|--------|--------|-------|
| Detection Accuracy | >90% | On validation set |
| False Positive Rate | <5% | On defect-free images |
| Inference Time | <1s | Single image on GPU |
| Localization Error | <5 pixels | Center point accuracy |

## Troubleshooting

### No CUDA Available
Use CPU mode:
```bash
python scripts/analyze_image.py --image sample.jpg --device cpu
```

### Low Detection Accuracy
- Adjust threshold: `--threshold 0.3` (lower for more detections)
- Collect more training data
- Train for more epochs

### Memory Issues
- Reduce batch size in training
- Use smaller images (resize before analysis)

## Dataset Guidelines

### Image Requirements
- **Format**: JPG, PNG
- **Resolution**: 800x800 or higher recommended
- **Quality**: Clear, well-lit images
- **Variety**: Multiple angles, lighting conditions

### Annotation Tips
- Use tools like LabelImg or CVAT for annotation
- Ensure tight bounding boxes around defects
- Include defect-free samples for robustness
- Aim for 100+ images per defect type

## Citation

If using this system, please cite:
```
@article{faster_rcnn,
  title={Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks},
  author={Ren, Shaoqing and He, Kaiming and Girshick, Ross and Sun, Jian},
  journal={NIPS},
  year={2015}
}
```

## License
MIT License

