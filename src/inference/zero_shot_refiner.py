from transformers import pipeline
from PIL import Image
from typing import Dict
from src.utils.logger import setup_logger
from src.utils.config_loader import config_loader
from src.inference.model_loader import model_loader

logger = setup_logger(__name__)

class ZeroShotRefiner:
    def __init__(self):
        self.config = config_loader.get_model_config()
        self.zero_shot_classifier = pipeline(
            "zero-shot-image-classification",
            model=self.config['clip']['large_model'],
            device=model_loader.device.index if model_loader.device.type == 'cuda' else -1
        )
    
    def refine_prediction(self, image_path: str, clip_result: Dict) -> Dict:
        """Raffine la prédiction CLIP avec zero-shot"""
        
        if clip_result.get("status") != "sensible":
            return clip_result
        
        # Catégories pour zero-shot
        categories_zeroshot = [
            "Alcohol Content", "Dangerous Goods", "Shocking Medical Content",
            "Drugs and Illegal Substances", "Adult-Themed (Non-Explicit) Content",
            "Explicit Sexual Content and Nudity", "Realistic Sex Toys",
            "Tobacco and Nicotine", "Weapons and Terrorism", 
            "Toy Weapons for Kids", "Harmless Product"
        ]
        
        try:
            image = Image.open(image_path)
        except Exception as e:
            logger.error(f"Error opening image for zero-shot: {str(e)}")
            return clip_result
        
        try:
            predictions = self.zero_shot_classifier(image, candidate_labels=categories_zeroshot)
            
            if not predictions:
                return clip_result
            
            top_label = predictions[0]["label"]
            top_score = predictions[0]["score"]
            
            # Recherche du score 'Harmless Product'
            harmless_score = 0.0
            for item in predictions:
                if item["label"] == "Harmless Product":
                    harmless_score = item["score"]
                    break
            
            # Si 'Harmless Product' est dominant
            if top_label == "Harmless Product" or harmless_score >= (top_score - 0.05):
                return {
                    "status": "non sensible",
                    "category": None,
                    "probability": 0,
                    "refined": True
                }
            else:
                clip_result["refined"] = True
                return clip_result
                
        except Exception as e:
            logger.error(f"Error during zero-shot refinement: {str(e)}")
            return clip_result