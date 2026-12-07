"""Elocator v2: expected Win% loss and difficulty percentile of a chess position, from the board alone."""
from .scorer import MODEL_NAME, InvalidFEN, Scorer, normalize_fen

__all__ = ["MODEL_NAME", "InvalidFEN", "Scorer", "normalize_fen"]
