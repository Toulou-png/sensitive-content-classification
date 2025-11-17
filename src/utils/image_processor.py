from PIL import Image
import hashlib
import os
from typing import Optional

class ImageProcessor:
    @staticmethod
    def load_image(image_path: str) -> Image.Image:
        """Charge et valide une image"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            image = Image.open(image_path).convert("RGB")
            return image
        except Exception as e:
            raise ValueError(f"Error loading image: {str(e)}")
    
    @staticmethod
    def generate_image_hash(image_path: str) -> str:
        """Génère un hash unique pour une image"""
        with open(image_path, 'rb') as f:
            image_hash = hashlib.md5(f.read()).hexdigest()
        return image_hash
    
    @staticmethod
    def validate_image_size(image: Image.Image, max_size: tuple = (2048, 2048)) -> bool:
        """Valide la taille de l'image"""
        return image.size[0] <= max_size[0] and image.size[1] <= max_size[1]