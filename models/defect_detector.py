import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class DefectDetector:
    """
    Defect Detection System for Manufacturing Quality Inspection
    Detects and classifies defects: scratches, misalignment, missing components
    """

    def __init__(self, num_classes=4, device='cuda'):
        """
        Args:
            num_classes: Number of classes (background + 3 defect types)
            device: 'cuda' or 'cpu'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes

        # Load Faster R-CNN model
        self.model = fasterrcnn_resnet50_fpn(weights=None, pretrained=False)

        # Replace classifier head
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        self.model.to(self.device)

        # Defect type mapping
        self.defect_types = {
            0: 'background',
            1: 'scratch',
            2: 'misalignment',
            3: 'missing_component'
        }

        # Severity assessment thresholds
        self.severity_thresholds = {
            'low': (0.5, 0.7),
            'medium': (0.7, 0.85),
            'high': (0.85, 1.0)
        }

    def train_mode(self):
        """Set model to training mode"""
        self.model.train()

    def eval_mode(self):
        """Set model to evaluation mode"""
        self.model.eval()

    def forward(self, images, targets=None):
        """
        Forward pass through model

        Args:
            images: List of image tensors
            targets: List of target dicts (for training)

        Returns:
            Training: loss dict
            Inference: predictions
        """
        if targets is not None:
            return self.model(images, targets)
        else:
            return self.model(images)

    def predict(self, image_tensor):
        """
        Run inference on single image

        Args:
            image_tensor: Input image tensor [3, H, W]

        Returns:
            predictions: Dict with boxes, scores, labels
        """
        self.eval_mode()
        with torch.no_grad():
            predictions = self.model([image_tensor.to(self.device)])
        return predictions[0]

    def analyze_defects(self, predictions, score_threshold=0.5):
        """
        Analyze predictions and extract defect information

        Args:
            predictions: Model predictions dict
            score_threshold: Minimum confidence threshold

        Returns:
            results: List of defect info dicts
        """
        boxes = predictions['boxes'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()

        results = []

        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            if score < score_threshold:
                continue

            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            severity = self._assess_severity(score)

            defect_info = {
                'defect_id': i + 1,
                'type': self.defect_types.get(int(label), 'unknown'),
                'confidence': float(score),
                'bounding_box': {
                    'x1': float(x1),
                    'y1': float(y1),
                    'x2': float(x2),
                    'y2': float(y2)
                },
                'center': {
                    'x': float(center_x),
                    'y': float(center_y)
                },
                'severity': severity,
                'area': float((x2 - x1) * (y2 - y1))
            }

            results.append(defect_info)

        return results

    def _assess_severity(self, confidence_score):
        """
        Assess defect severity based on confidence score

        Args:
            confidence_score: Prediction confidence

        Returns:
            severity: 'low', 'medium', or 'high'
        """
        for severity, (low, high) in self.severity_thresholds.items():
            if low <= confidence_score < high:
                return severity
        return 'high'

    def save_model(self, path):
        """Save model weights"""
        torch.save(self.model.state_dict(), path)
        print(f'Model saved to {path}')

    def load_model(self, path):
        """Load model weights"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f'Model loaded from {path}')