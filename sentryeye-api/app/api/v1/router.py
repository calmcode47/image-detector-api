from fastapi import APIRouter
from app.api.v1 import predict, health

router = APIRouter(prefix="/api/v1")
router.include_router(predict.router, tags=["Prediction"])
router.include_router(health.router, tags=["Health"])
