import yaml
import os
from typing import Dict, Any
base_dir = os.path.dirname(os.path.abspath(__file__))


class ConfigLoader:
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = os.path.abspath(os.path.join(base_dir, "..", "..", config_dir))
        self._configs = {}
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        if config_name in self._configs:
            return self._configs[config_name]
        
        config_path = os.path.join(self.config_dir, f"{config_name}.yaml")
        print(f"Loading config from: {config_path}")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        
        self._configs[config_name] = config
        return config
    
    def get_base_config(self) -> Dict[str, Any]:
        return self.load_config("base_config")
    
    def get_model_config(self) -> Dict[str, Any]:
        return self.load_config("model_config")
    
    def get_api_config(self) -> Dict[str, Any]:
        return self.load_config("api_config")

# Instance globale
config_loader = ConfigLoader()
