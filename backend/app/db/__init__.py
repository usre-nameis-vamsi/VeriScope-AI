"""PostgreSQL database layer for VeriScope AI."""

from .base import Base
from .database import DatabaseManager, check_database_health, get_db
from .models import (
    AnalysisFeedback,
    AnalysisHistory,
    EvidenceAssessment,
    ExtractedClaim,
    FactCheckReport,
    RetrievedEvidence,
    User,
)

__all__ = [
    "AnalysisFeedback",
    "AnalysisHistory",
    "Base",
    "DatabaseManager",
    "EvidenceAssessment",
    "ExtractedClaim",
    "FactCheckReport",
    "RetrievedEvidence",
    "User",
    "check_database_health",
    "get_db",
]
