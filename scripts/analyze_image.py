import sys
sys.path.append('.')

import argparse
import torch
from models.defect_detector import DefectDetector
from utils.preprocessing import DefectPreprocessor
from utils.visualization import visualize_defects, create_defect_report

def main(args):
    print('='*70)
    print('AUTOMATED QUALITY INSPECTION SYSTEM')
    print('='*70)

    # Initialize detector
    print('\n[1/5] Initializing defect detector...')
    detector = DefectDetector(num_classes=4, device=args.device)

    if args.checkpoint:
        detector.load_model(args.checkpoint)
    else:
        print('WARNING: No checkpoint provided. Using untrained model.')

    # Initialize preprocessor
    print('[2/5] Initializing preprocessor...')
    preprocessor = DefectPreprocessor()

    # Load and preprocess image
    print(f'[3/5] Loading image: {args.image}')
    image_tensor, original_image = preprocessor.preprocess_image(args.image)

    # Run detection
    print('[4/5] Detecting defects...')
    predictions = detector.predict(image_tensor)

    # Analyze defects
    print('[5/5] Analyzing defects...')
    defects = detector.analyze_defects(predictions, score_threshold=args.threshold)

    # Print results
    print('\n' + '='*70)
    print('DETECTION RESULTS')
    print('='*70)
    print(f'Total defects detected: {len(defects)}')

    if len(defects) == 0:
        print('\n✓ No defects detected. Product passed quality inspection.')
    else:
        print('\n⚠ Defects found:')
        print('-'*70)

        for defect in defects:
            print(f"\nDefect #{defect['defect_id']}")
            print(f"  Type: {defect['type']}")
            print(f"  Confidence: {defect['confidence']:.3f}")
            print(f"  Center Position: ({defect['center']['x']:.1f}, {defect['center']['y']:.1f})")
            print(f"  Bounding Box: ({defect['bounding_box']['x1']:.1f}, {defect['bounding_box']['y1']:.1f}) to ({defect['bounding_box']['x2']:.1f}, {defect['bounding_box']['y2']:.1f})")
            print(f"  Severity: {defect['severity'].upper()}")
            print(f"  Area: {defect['area']:.1f} pixels²")

    # Generate visualization
    print('\n' + '='*70)
    print('GENERATING OUTPUTS')
    print('='*70)
    print(f'[1/2] Creating visualization: {args.output}')
    visualize_defects(original_image, defects, args.output)

    # Generate report
    print(f'[2/2] Creating JSON report: {args.report}')
    report = create_defect_report(defects, args.report)

    # Summary statistics
    print('\n' + '='*70)
    print('SUMMARY STATISTICS')
    print('='*70)
    if len(defects) > 0:
        print(f"Average Confidence: {report['average_confidence']:.3f}")
        print(f"\nDefects by Type:")
        for defect_type, count in report['defects_by_type'].items():
            print(f"  {defect_type}: {count}")
        print(f"\nDefects by Severity:")
        for severity, count in report['defects_by_severity'].items():
            print(f"  {severity.upper()}: {count}")

    print('\n' + '='*70)
    print('ANALYSIS COMPLETE')
    print('='*70)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Automated Quality Inspection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Analyze with trained model
  python scripts/analyze_image.py --image sample.jpg --checkpoint checkpoints/model.pth

  # Custom threshold and output paths
  python scripts/analyze_image.py --image sample.jpg --checkpoint checkpoints/model.pth --threshold 0.6 --output result.jpg
        '''
    )

    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint (optional for demo)')
    parser.add_argument('--output', type=str, default='defect_analysis.jpg',
                       help='Output image path')
    parser.add_argument('--report', type=str, default='defect_report.json',
                       help='Output JSON report path')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Detection confidence threshold (0-1)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use: cuda or cpu')

    args = parser.parse_args()
    main(args)