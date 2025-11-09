"""
Bengali ASR Curriculum Learning Package
"""

__version__ = "1.0.0"

# Handle both relative imports (when used as module) and absolute imports (when run directly)
try:
    from .data_preparation import BengaliASRDataPreparation
    from .text_preprocessing import BengaliTextPreprocessor
    from .dataset_loader import (
        BengaliASRDataset,
        create_data_loader,
        load_curriculum_stage,
        collate_fn
    )
    from .train_curriculum import CurriculumTrainer
    from .evaluation import (
        evaluate_model,
        evaluate_all_stages,
        evaluate_by_difficulty,
        compute_metrics_from_predictions
    )
    from .save_model import save_final_model, create_inference_script
    from .analysis_reporting import CurriculumAnalysis
except ImportError:
    # Fallback for direct execution
    from data_preparation import BengaliASRDataPreparation
    from text_preprocessing import BengaliTextPreprocessor
    from dataset_loader import (
        BengaliASRDataset,
        create_data_loader,
        load_curriculum_stage,
        collate_fn
    )
    from train_curriculum import CurriculumTrainer
    from evaluation import (
        evaluate_model,
        evaluate_all_stages,
        evaluate_by_difficulty,
        compute_metrics_from_predictions
    )
    from save_model import save_final_model, create_inference_script
    from analysis_reporting import CurriculumAnalysis

__all__ = [
    "BengaliASRDataPreparation",
    "BengaliTextPreprocessor",
    "BengaliASRDataset",
    "create_data_loader",
    "load_curriculum_stage",
    "collate_fn",
    "CurriculumTrainer",
    "evaluate_model",
    "evaluate_all_stages",
    "evaluate_by_difficulty",
    "compute_metrics_from_predictions",
    "save_final_model",
    "create_inference_script",
    "CurriculumAnalysis",
]

