"""Database repository interfaces."""

from .analysis_repository import AnalysisRepository
from .fact_check_repository import FactCheckRepository
from .support_note_repository import SupportNoteRepository
from .user_repository import UserRepository

__all__ = [
    "AnalysisRepository",
    "FactCheckRepository",
    "SupportNoteRepository",
    "UserRepository",
]
