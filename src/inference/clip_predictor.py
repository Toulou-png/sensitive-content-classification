import math
import torch
from PIL import Image
from typing import Dict, List, Optional
from src.utils.logger import setup_logger
from src.utils.config_loader import config_loader
from src.inference.model_loader import model_loader

logger = setup_logger(__name__)

class CLIPPredictor:
    def __init__(self):
        self.config = config_loader.get_model_config()
        self.model, self.processor = model_loader.get_base_model()
        self.offset = self.config['classification']['offset']
        
    def classify_sensitive_content(self, image_path: str) -> Dict:
        """Classification du contenu sensible avec CLIP"""
        
        # Chargement de l'image
        from src.utils.image_processor import ImageProcessor
        try:
            image = ImageProcessor.load_image(image_path)
        except Exception as e:
            return {"status": "error", "message": str(e)}
        
        # Préparation des descriptions
        descriptions_groups = self.config['descriptions_groups']
        group_names = self.config['group_names']
        display_names = self.config['display_names']
        thresholds = [self.config['classification']['thresholds'][key] 
                     for key in ['alcohol', 'dangerous_goods', 'medical_content', 
                                'drugs', 'adult_content', 'explicit_content', 
                                'sex_toys', 'tobacco', 'weapons', 'toy_weapons']]
        
        # Aplatissement des descriptions
        flattened_descriptions = []
        for group in descriptions_groups.values():
            flattened_descriptions.extend(group)
        
        # Inférence CLIP
        try:
            inputs = self.processor(
                text=flattened_descriptions, 
                images=image, 
                return_tensors="pt", 
                padding=True
            ).to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits_per_image[0]
            
            # Traitement des résultats
            result = self._process_logits(
                logits, descriptions_groups, group_names, 
                display_names, thresholds
            )
            
            logger.info(f"Classification result: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Error during classification: {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def _process_logits(self, logits, descriptions_groups, group_names, 
                       display_names, thresholds) -> Dict:
        """Traite les logits pour produire la classification finale"""
        
        is_sensitive = False
        highest_prob = 0.0
        dominant_cat = None
        index = 0
        
        for idx, (group_name, descriptions) in enumerate(descriptions_groups.items()):
            size = len(descriptions)
            group_logits = logits[index:index + size]
            mean_logit = group_logits.mean().item()
            index += size
            
            # Application de la sigmoïde calibrée
            prob = 1.0 / (1.0 + math.exp(-(mean_logit - self.offset)))
            
            # Détection de la catégorie dominante
            if prob > highest_prob:
                highest_prob = prob
                dominant_cat = group_names[idx]
            
            # Vérification du seuil de sensibilité
            if prob >= thresholds[idx]:
                is_sensitive = True
        
        final_display_category = display_names.get(dominant_cat, "Unknown")
        
        # Cas spécial : jouets d'enfants => toujours non sensible
        if final_display_category == "Toy Weapons for Kids":
            return {
                "status": "non sensible",
                "category": final_display_category,
                "probability": highest_prob
            }
        
        # Résultat final
        if is_sensitive:
            return {
                "status": "sensible",
                "category": final_display_category,
                "probability": highest_prob
            }
        else:
            return {
                "status": "non sensible",
                "category": None,
                "probability": 0
            }