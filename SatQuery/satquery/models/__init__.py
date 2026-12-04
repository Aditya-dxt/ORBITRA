"""Models package for SatQuery."""

from .checkpoint_loader import find_checkpoint, inspect_checkpoint
from .classifier import SemanticChangeClassifier
from .siamese_unet import TORCH_AVAILABLE, SiameseUNetAttention
from .trainer import compute_binary_segmentation_stats, discover_split_triplets

__all__ = [
    "SemanticChangeClassifier",
    "SiameseUNetAttention",
    "TORCH_AVAILABLE",
    "find_checkpoint",
    "inspect_checkpoint",
    "compute_binary_segmentation_stats",
    "discover_split_triplets",
]

if TORCH_AVAILABLE:
    from .trainer import HybridChangeLoss, SiamesePairTorchDataset, SiameseTrainer

    __all__.extend(["HybridChangeLoss", "SiamesePairTorchDataset", "SiameseTrainer"])
