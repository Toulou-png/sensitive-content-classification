from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from enum import Enum

class PredictionStatus(str, Enum):
    SENSIBLE = "sensible"
    NON_SENSIBLE = "non sensible"
    ERROR = "error"

class PredictionRequest(BaseModel):
    image_url: Optional[str] = Field(None, description="URL de l'image à analyser")
    image_base64: Optional[str] = Field(None, description="Image encodée en base64")

class PredictionResponse(BaseModel):
    status: PredictionStatus
    category: Optional[str] = None
    probability: float = Field(0.0, ge=0.0, le=1.0)
    confidence: str = Field(..., description="Confiance de la prédiction")
    request_id: str = Field(..., description="ID unique de la requête")
    processing_time: float = Field(..., description="Temps de traitement en secondes")
    refined: bool = Field(False, description="Si la prédiction a été raffinée")

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
    model_loaded: bool

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None