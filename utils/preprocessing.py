import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T

class DefectPreprocessor:
    """Image preprocessing for defect detection"""

    def __init__(self, target_size=(800, 800)):
        self.target_size = target_size

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def preprocess_image(self, image_path):
        """
        Load and preprocess image

        Args:
            image_path: Path to image file

        Returns:
            image_tensor: Preprocessed tensor
            original_image: Original image array
        """
        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image)

        # Transform to tensor
        image_tensor = self.transform(image)

        return image_tensor, original_image

    def enhance_image(self, image):
        """
        Enhance image for better defect visibility

        Args:
            image: Input image (RGB numpy array)

        Returns:
            enhanced: Enhanced grayscale image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Denoise
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)

        return denoised

    def apply_edge_detection(self, image):
        """
        Apply edge detection for defect boundaries

        Args:
            image: Grayscale image

        Returns:
            edges: Edge-detected image
        """
        edges = cv2.Canny(image, 50, 150)
        return edges

    def create_binary_mask(self, image, threshold_value=127):
        """
        Create binary mask for defect regions

        Args:
            image: Input image
            threshold_value: Thresholding value

        Returns:
            mask: Binary mask
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Threshold
        _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        return cleaned