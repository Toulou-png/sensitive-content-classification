import time
import uuid
from fastapi import Request
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

async def log_requests(request: Request, call_next):
    """Middleware pour logger les requêtes"""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    # Log de la requête entrante
    logger.info(f"Request {request_id}: {request.method} {request.url}")
    
    # Ajout de l'ID de requête dans l'état
    request.state.request_id = request_id
    
    # Traitement de la requête
    response = await call_next(request)
    
    # Calcul du temps de traitement
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    response.headers["X-Request-ID"] = request_id
    
    # Log de la réponse
    logger.info(f"Response {request_id}: {response.status_code} - {process_time:.3f}s")
    
    return response