import pytest
import torch

from src.integrity import IntegrityViolationError, SemanticRetrievalChecker
from src.models import BidirectionalLGMM, safe_l2_normalize


def test_semantic_checker_passes_diverse_valid_batch(checker_2, normalized_batch):
    """Healthy, diverse L2-normalized batches should pass without error."""
    audio, text = normalized_batch
    checker_2.check_representation_diversity(audio, "valid_audio")
    checker_2.check_representation_diversity(text, "valid_text")