import cv2
import numpy as np
import json
from datetime import datetime

# Color mapping for defect types (BGR for OpenCV)
DEFECT_COLORS = {
    'scratch': (0, 0, 255),           # Red
    'misalignment': (0, 255, 0),      # Green
    'missing_component': (255, 0, 0), # Blue
    'unknown': (128, 128, 128)        # Gray
}

def visualize_defects(image, defects, output_path=None):
    """
    Visualize detected defects on image

    Args:
        image: Original image (RGB numpy array)
        defects: List of defect dicts from analyze_defects()
        output_path: Optional path to save visualization

    Returns:
        image_vis: Visualized image
    """
    # Convert RGB to BGR for OpenCV
    if isinstance(image, np.ndarray) and image.shape[2] == 3:
        image_vis = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)
    else:
        image_vis = image.copy()

    for defect in defects:
        bbox = defect['bounding_box']
        x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])

        # Get color for defect type
        color = DEFECT_COLORS.get(defect['type'], DEFECT_COLORS['unknown'])

        # Draw bounding box
        cv2.rectangle(image_vis, (x1, y1), (x2, y2), color, 2)

        # Draw center point
        center = defect['center']
        center_x, center_y = int(center['x']), int(center['y'])
        cv2.circle(image_vis, (center_x, center_y), 5, (0, 255, 255), -1)

        # Prepare labels
        label_main = f"{defect['type']}: {defect['confidence']:.2f}"
        label_severity = f"Severity: {defect['severity']}"
        label_center = f"({center_x}, {center_y})"

        # Draw label background
        label_size, _ = cv2.getTextSize(label_main, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(image_vis, 
                     (x1, y1 - 55), 
                     (x1 + max(label_size[0], 120), y1), 
                     color, -1)

        # Draw label text
        cv2.putText(image_vis, label_main, (x1, y1 - 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(image_vis, label_severity, (x1, y1 - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(image_vis, label_center, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Add summary text
    summary = f"Total Defects: {len(defects)}"
    cv2.putText(image_vis, summary, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Save if path provided
    if output_path:
        cv2.imwrite(output_path, image_vis)
        print(f'Visualization saved to {output_path}')

    return image_vis

def create_defect_report(defects, output_json='defect_report.json'):
    """
    Create detailed JSON report of defects

    Args:
        defects: List of defect dicts
        output_json: Output JSON file path

    Returns:
        report: Report dictionary
    """
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_defects': len(defects),
        'defects_by_type': {},
        'defects_by_severity': {
            'low': 0,
            'medium': 0,
            'high': 0
        },
        'average_confidence': 0.0,
        'detailed_defects': defects
    }

    # Count by type
    for defect in defects:
        defect_type = defect['type']
        severity = defect['severity']

        if defect_type not in report['defects_by_type']:
            report['defects_by_type'][defect_type] = 0
        report['defects_by_type'][defect_type] += 1

        report['defects_by_severity'][severity] += 1

    # Calculate average confidence
    if len(defects) > 0:
        report['average_confidence'] = sum(d['confidence'] for d in defects) / len(defects)

    # Save to JSON
    with open(output_json, 'w') as f:
        json.dump(report, f, indent=2)

    print(f'Report saved to {output_json}')
    return report