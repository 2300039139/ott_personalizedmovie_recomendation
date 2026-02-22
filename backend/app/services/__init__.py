"""
Services package initialization
"""
from app.services.tmdb_service import tmdb_service
from app.services.nlp_processor import get_nlp_processor
from app.services.recommendation_engine import recommendation_engine

__all__ = [
    "tmdb_service",
    "get_nlp_processor",
    "recommendation_engine"
]
