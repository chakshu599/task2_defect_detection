import sys
sys.path.append('.')

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import argparse
import os
import json
from tqdm import tqdm

from models.defect_detector import DefectDetector
from utils.preprocessing import DefectPreprocessor

class DefectDataset(Dataset):
    """Custom dataset for defect detection"""

    def __init__(self, image_dir, annotation_file, preprocessor):
        self.image_dir = image_dir
        self.preprocessor = preprocessor

        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)

        self.image_ids = list(self.annotations.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = os.path.join(self.image_dir, f'{image_id}.jpg')

        image_tensor, _ = self.preprocessor.preprocess_image(image_path)

        annotation = self.annotations[image_id]
        boxes = torch.tensor(annotation['boxes'], dtype=torch.float32)
        labels = torch.tensor(annotation['labels'], dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels
        }

        return image_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))

def train_model(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Initialize detector
    detector = DefectDetector(num_classes=4, device=device)
    detector.train_mode()

    # Initialize preprocessor
    preprocessor = DefectPreprocessor()

    # Load dataset
    print('Loading dataset...')
    train_dataset = DefectDataset(
        image_dir=args.image_dir,
        annotation_file=args.annotation_file,
        preprocessor=preprocessor
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers
    )

    # Optimizer
    params = [p for p in detector.model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)

    # Create checkpoint directory
    os.makedirs('checkpoints', exist_ok=True)

    print(f'Training for {args.epochs} epochs...')

    for epoch in range(1, args.epochs + 1):
        detector.train_mode()
        epoch_loss = 0

        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')

        for images, targets in progress_bar:
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = detector.forward(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            progress_bar.set_postfix({'loss': f'{losses.item():.4f}'})

        avg_loss = epoch_loss / len(train_loader)
        print(f'Epoch {epoch}: Average Loss = {avg_loss:.4f}')

        if epoch % args.save_interval == 0:
            checkpoint_path = f'checkpoints/defect_detector_epoch_{epoch}.pth'
            detector.save_model(checkpoint_path)

    print('Training completed!')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--annotation_file', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--save_interval', type=int, default=5)

    args = parser.parse_args()
    train_model(args)