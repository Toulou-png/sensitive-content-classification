from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import time
import os
import tempfile

from typing import Dict, Any

from src.api.schemas import (
    PredictionRequest, PredictionResponse, HealthResponse, ErrorResponse
)
from src.api.middleware import log_requests
from src.inference.clip_predictor import CLIPPredictor
from src.inference.zero_shot_refiner import ZeroShotRefiner
from src.utils.config_loader import config_loader
from src.utils.logger import setup_logger
from src.utils.image_processor import ImageProcessor

logger = setup_logger(__name__)

# === App initialization === #
app = FastAPI(
    title="Sensitive Content Detection API",
    version="1.0.0",
    description="API for detecting sensitive content in images using CLIP models"
)

# === CORS Middleware === #
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Custom Middleware === #
app.middleware("http")(log_requests)

# === Load Models === #
clip_predictor = CLIPPredictor()
zero_shot_refiner = ZeroShotRefiner()


# === Routes === #
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Sensitive Content Detection API"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """API health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        version="1.0.0",
        model_loaded=True
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    image: UploadFile = File(..., description="Image à analyser")
):
    """Main prediction endpoint."""
    start_time = time.time()
    request_id = getattr(request.state, 'request_id', 'unknown')

    if not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Le fichier doit être une image."
        )

    # Create temporary file safely
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{image.filename}") as tmp:
            temp_path = tmp.name
            tmp.write(await image.read())

        # Run CLIP classification
        clip_result = clip_predictor.classify_sensitive_content(temp_path)

        # Optional refinement
        if clip_result.get("status") == "sensible":
            final_result = zero_shot_refiner.refine_prediction(temp_path, clip_result)
        else:
            final_result = clip_result

        probability = final_result.get("probability", 0.0)
        processing_time = time.time() - start_time

        # Determine confidence level
        if probability > 0.8:
            confidence = "high"
        elif probability > 0.6:
            confidence = "medium"
        else:
            confidence = "low"

        return PredictionResponse(
            status=final_result["status"],
            category=final_result.get("category"),
            probability=probability,
            confidence=confidence,
            request_id=request_id,
            processing_time=processing_time,
            refined=final_result.get("refined", False)
        )

    except Exception as e:
        logger.error(f"[{request_id}] Error in prediction endpoint: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error")

    finally:
        # Ensure cleanup even if an error occurs
        if "temp_path" in locals() and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


@app.exception_handler(500)
async def internal_exception_handler(request: Request, exc: Exception):
    """Global internal error handler."""
    request_id = getattr(request.state, 'request_id', 'unknown')
    error_response = ErrorResponse(
        error="Internal server error",
        detail=str(exc),
        request_id=request_id
    )
    return JSONResponse(
        status_code=500,
        content=error_response.dict()
    )


# === Server Startup === #
if __name__ == "__main__":
    api_config = config_loader.get_api_config()
    uvicorn.run(
        app,
        host=api_config['server']['host'],
        port=api_config['server']['port'],
        reload=api_config['server']['reload']
    )
