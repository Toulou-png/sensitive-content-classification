import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class PerformanceTracker:
    def __init__(self, log_file: str = "logs/predictions.jsonl"):
        self.log_file = log_file
        
    def log_prediction(self, prediction_data: Dict):
        """Log une prédiction avec ses métriques"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "request_id": prediction_data.get("request_id"),
            "status": prediction_data.get("status"),
            "category": prediction_data.get("category"),
            "probability": prediction_data.get("probability"),
            "processing_time": prediction_data.get("processing_time"),
            "refined": prediction_data.get("refined", False)
        }
        
        with open(self.log_file, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    
    def get_daily_metrics(self) -> Dict:
        """Calcule les métriques quotidiennes"""
        try:
            df = pd.read_json(self.log_file, lines=True)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            today = datetime.now().date()
            today_data = df[df['timestamp'].dt.date == today]
            
            if today_data.empty:
                return {"total_predictions": 0}
            
            return {
                "total_predictions": len(today_data),
                "sensitive_rate": (today_data['status'] == 'sensible').mean(),
                "avg_confidence": today_data['probability'].mean(),
                "avg_processing_time": today_data['processing_time'].mean(),
                "refinement_rate": today_data['refined'].mean(),
                "category_distribution": today_data['category'].value_counts().to_dict()
            }
            
        except Exception as e:
            logger.error(f"Error computing daily metrics: {str(e)}")
            return {"error": str(e)}