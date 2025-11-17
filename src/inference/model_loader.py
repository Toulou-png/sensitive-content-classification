import torch
from transformers import CLIPModel, CLIPProcessor
from src.utils.logger import setup_logger
from src.utils.config_loader import config_loader

logger = setup_logger(__name__)

class ModelLoader:
    def __init__(self):
        self.config = config_loader.get_model_config()
        self.device = self._get_device()
        self.models = {}
        self.processors = {}
    
    def _get_device(self) -> torch.device:
        """Détermine automatiquement le device"""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    def load_clip_model(self, model_name: str) -> tuple:
        """Charge un modèle CLIP et son processeur"""
        if model_name in self.models:
            return self.models[model_name], self.processors[model_name]
        
        try:
            logger.info(f"Loading CLIP model: {model_name}")
            model = CLIPModel.from_pretrained(model_name).to(self.device)
            processor = CLIPProcessor.from_pretrained(model_name)
            
            self.models[model_name] = model
            self.processors[model_name] = processor
            
            logger.info(f"Successfully loaded {model_name} on {self.device}")
            return model, processor
            
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {str(e)}")
            raise
    
    def get_base_model(self):
        """Retourne le modèle CLIP de base"""
        return self.load_clip_model(self.config['clip']['base_model'])
    
    def get_large_model(self):
        """Retourne le modèle CLIP large pour zero-shot"""
        return self.load_clip_model(self.config['clip']['large_model'])

# Singleton
model_loader = ModelLoader()