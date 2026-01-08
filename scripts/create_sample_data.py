import os
import json

def create_sample_structure():
    # Create directories
    os.makedirs('data/defect_images', exist_ok=True)
    os.makedirs('data/defect_free', exist_ok=True)

    # Create sample annotations
    sample_annotations = {
        "sample_001": {
            "boxes": [[100, 150, 200, 250], [300, 100, 400, 180]],
            "labels": [1, 2],
            "defect_types": ["scratch", "misalignment"]
        },
        "sample_002": {
            "boxes": [[50, 50, 120, 100]],
            "labels": [3],
            "defect_types": ["missing_component"]
        },
        "sample_003": {
            "boxes": [[200, 300, 280, 380], [400, 400, 500, 480], [150, 100, 200, 150]],
            "labels": [1, 1, 2],
            "defect_types": ["scratch", "scratch", "misalignment"]
        }
    }

    # Save annotations
    with open('data/annotations.json', 'w') as f:
        json.dump(sample_annotations, f, indent=2)

    print('✓ Created data directory structure')
    print('✓ Created sample annotations.json')
    print('\nNext steps:')
    print('1. Add your defect images to data/defect_images/')
    print('2. Add defect-free images to data/defect_free/')
    print('3. Update annotations.json with actual bounding boxes')
    print('\nAnnotation format:')
    print('{')
    print('  "image_name": {')
    print('    "boxes": [[x1, y1, x2, y2], ...],')
    print('    "labels": [1=scratch, 2=misalignment, 3=missing_component],')
    print('    "defect_types": ["scratch", "misalignment", ...]')
    print('  }')
    print('}')

if __name__ == '__main__':
    create_sample_structure()