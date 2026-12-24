"""Versioned v1 API router aggregator."""

from fastapi import APIRouter

from .auth import router as auth_router
from .fact_check import router as fact_check_router
from .health import router as health_router
from .history import router as history_router
from .model import router as model_router
from .predict import router as predict_router
from .support import router as support_router
from .users import router as users_router

api_v1_router = APIRouter()
api_v1_router.include_router(auth_router, tags=["Authentication"])
api_v1_router.include_router(users_router, tags=["Users"])
api_v1_router.include_router(health_router, tags=["Health"])
api_v1_router.include_router(predict_router, tags=["Prediction"])
api_v1_router.include_router(fact_check_router, tags=["Fact Checking & Evidence"])
api_v1_router.include_router(history_router, tags=["History & Feedback"])
api_v1_router.include_router(support_router, tags=["Help & Support"])
api_v1_router.include_router(model_router, tags=["Model Info"])

__all__ = ["api_v1_router"]
