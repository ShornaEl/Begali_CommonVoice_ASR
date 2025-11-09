#!/usr/bin/env python3
"""
Step 8: Validation and Evaluation
Evaluate each stage on a held-out validation set.
Calculate Word Error Rate (WER) and Character Error Rate (CER).
Observe performance improvements across difficulty stages.
"""

import torch
import numpy as np
from jiwer import wer, cer
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor
import yaml
import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd

# Handle both relative imports (when used as module) and absolute imports (when run directly)
try:
    from .dataset_loader import create_data_loader, load_curriculum_stage
    from .text_preprocessing import BengaliTextPreprocessor
except ImportError:
    from dataset_loader import create_data_loader, load_curriculum_stage
    from text_preprocessing import BengaliTextPreprocessor

def compute_metrics_from_predictions(predictions, references):
    """Compute WER and CER metrics from predictions and references"""
    wer_score = wer(references, predictions)
    cer_score = cer(references, predictions)
    
    return {
        "wer": wer_score,
        "cer": cer_score
    }

def evaluate_model(model, processor, data_loader, device, save_predictions=False, output_file=None):
    """
    Evaluate model on a dataset
    
    Args:
        model: Trained model
        processor: Wav2Vec2Processor
        data_loader: DataLoader for evaluation
        device: Device to run evaluation on
        save_predictions: Whether to save predictions
        output_file: File to save predictions to
    """
    model.eval()
    
    all_predictions = []
    all_references = []
    all_audio_paths = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_values = batch['input_values'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            # Get predictions
            logits = model(input_values, attention_mask=attention_mask).logits
            pred_ids = torch.argmax(logits, dim=-1)
            
            # Decode predictions
            pred_str = processor.batch_decode(pred_ids)
            
            # Decode labels (handle -100 padding tokens)
            if isinstance(labels, torch.Tensor):
                labels_for_decode = labels.clone()
                if processor.tokenizer.pad_token_id is not None:
                    labels_for_decode[labels_for_decode == -100] = processor.tokenizer.pad_token_id
                label_str = processor.batch_decode(labels_for_decode, group_tokens=False)
            else:
                # If labels are already text strings
                label_str = labels if isinstance(labels, list) else [labels]
            
            # Store predictions and references
            all_predictions.extend(pred_str)
            all_references.extend(label_str)
            
            if 'audio_path' in batch:
                all_audio_paths.extend(batch['audio_path'])
    
    # Calculate metrics
    wer_score = wer(all_references, all_predictions)
    cer_score = cer(all_references, all_predictions)
    
    metrics = {
        'wer': wer_score,
        'cer': cer_score,
        'num_samples': len(all_references)
    }
    
    # Save predictions if requested
    if save_predictions and output_file:
        predictions_df = pd.DataFrame({
            'audio_path': all_audio_paths[:len(all_predictions)],
            'reference': all_references,
            'prediction': all_predictions
        })
        predictions_df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"Predictions saved to: {output_file}")
    
    return metrics, all_predictions, all_references

def evaluate_all_stages(config_path="config.yaml", model_dir="./checkpoints"):
    """Evaluate all curriculum stages"""
    # If config_path is relative, look for it in the project root
    config_file = Path(config_path)
    if not config_file.is_absolute():
        # Look in parent directory (project root)
        project_root = Path(__file__).parent.parent
        config_file = project_root / config_path
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load test data
    print("Loading test data...")
    test_data = load_curriculum_stage(1, split='test', cumulative=True)
    
    # Initialize processor and text preprocessor
    model_name = config['model']['model_name']
    cache_dir = config['model'].get('cache_dir', None)
    local_files_only = config['model'].get('local_files_only', False)
    
    # Handle cache directory path
    project_root = Path(__file__).parent.parent
    if cache_dir:
        cache_path = Path(cache_dir)
        if not cache_path.is_absolute():
            cache_path = project_root / cache_path
        cache_dir = str(cache_path)
    
    # Check if Bengali tokenizer exists
    tokenizer_path = project_root / "tokenizer"
    use_bengali_tokenizer = tokenizer_path.exists() and (tokenizer_path / "vocab.json").exists()
    
    try:
        if use_bengali_tokenizer:
            print("✓ Found Bengali tokenizer, using it for evaluation")
            # Load Bengali tokenizer
            bengali_tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(str(tokenizer_path))
            # Load feature extractor from base model
            feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                local_files_only=local_files_only
            )
            # Create processor with Bengali tokenizer
            processor = Wav2Vec2Processor(
                feature_extractor=feature_extractor,
                tokenizer=bengali_tokenizer
            )
        else:
            # Try to use model_utils for better error handling
            try:
                from .model_utils import load_model_safe
                processor, _ = load_model_safe(
                    model_name,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only
                )
            except ImportError:
                # Fallback to direct loading
                processor = Wav2Vec2Processor.from_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only
                )
    except Exception as e:
        error_msg = str(e)
        print(f"\n{'='*60}")
        print("MODEL LOADING ERROR")
        print(f"{'='*60}")
        if "401" in error_msg or "Unauthorized" in error_msg:
            print("\n🔐 AUTHENTICATION REQUIRED")
            print("\nTo fix this, run: huggingface-cli login")
            print("Or set local_files_only: true in config.yaml if model is downloaded")
        else:
            print(f"Error: {error_msg}")
        raise
    
    text_preprocessor = BengaliTextPreprocessor(config['text_preprocessing'])
    
    # Create test data loader
    test_loader = create_data_loader(
        test_data,
        processor,
        text_preprocessor,
        config,
        split='test',
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['system'].get('num_workers', 4)
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Evaluate each stage
    num_stages = config['curriculum']['num_stages']
    results = []
    
    for stage_num in range(1, num_stages + 1):
        stage_dir = Path(model_dir) / f"stage_{stage_num}" / "final_model"
        
        if not stage_dir.exists():
            print(f"Stage {stage_num} model not found at {stage_dir}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Evaluating Stage {stage_num}")
        print(f"{'='*60}")
        
        # Load model
        model = Wav2Vec2ForCTC.from_pretrained(str(stage_dir))
        model.to(device)
        
        # Evaluate
        output_file = Path(model_dir) / f"stage_{stage_num}" / "test_predictions.csv"
        metrics, predictions, references = evaluate_model(
            model,
            processor,
            test_loader,
            device,
            save_predictions=True,
            output_file=output_file
        )
        
        results.append({
            'stage': stage_num,
            'wer': metrics['wer'],
            'cer': metrics['cer'],
            'num_samples': metrics['num_samples']
        })
        
        print(f"Stage {stage_num} Results:")
        print(f"  WER: {metrics['wer']:.4f}")
        print(f"  CER: {metrics['cer']:.4f}")
    
    # Save results
    results_file = Path(model_dir) / "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("Evaluation Complete!")
    print(f"{'='*60}")
    print("\nResults Summary:")
    for result in results:
        print(f"Stage {result['stage']}: WER={result['wer']:.4f}, CER={result['cer']:.4f}")
    
    return results

def evaluate_by_difficulty(config_path="config.yaml", model_path=None):
    """Evaluate model performance by difficulty level"""
    # If config_path is relative, look for it in the project root
    config_file = Path(config_path)
    if not config_file.is_absolute():
        # Look in parent directory (project root)
        project_root = Path(__file__).parent.parent
        config_file = project_root / config_path
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    if model_path is None:
        project_root = Path(__file__).parent.parent
        model_path = project_root / Path(config['training']['output_dir']) / "final_model"
    
    # Load processor and model
    processor = Wav2Vec2Processor.from_pretrained(str(model_path))
    model = Wav2Vec2ForCTC.from_pretrained(str(model_path))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    text_preprocessor = BengaliTextPreprocessor(config['text_preprocessing'])
    
    # Load test data and group by difficulty
    test_data = load_curriculum_stage(1, split='test', cumulative=True)
    test_df = pd.DataFrame(test_data)
    
    # Evaluate on each difficulty quartile
    difficulty_results = []
    num_quartiles = 4
    
    for quartile in range(num_quartiles):
        q_start = quartile / num_quartiles
        q_end = (quartile + 1) / num_quartiles
        
        quartile_data = test_df[
            (test_df['difficulty_score'] >= q_start) & 
            (test_df['difficulty_score'] < q_end)
        ]
        
        if len(quartile_data) == 0:
            continue
        
        print(f"\nEvaluating difficulty quartile {quartile + 1} ({q_start:.2f}-{q_end:.2f})...")
        print(f"Samples: {len(quartile_data)}")
        
        # Create data loader
        quartile_loader = create_data_loader(
            quartile_data,
            processor,
            text_preprocessor,
            config,
            split='test',
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        # Evaluate
        metrics, _, _ = evaluate_model(
            model,
            processor,
            quartile_loader,
            device,
            save_predictions=False
        )
        
        difficulty_results.append({
            'quartile': quartile + 1,
            'difficulty_range': f"{q_start:.2f}-{q_end:.2f}",
            'num_samples': len(quartile_data),
            'wer': metrics['wer'],
            'cer': metrics['cer']
        })
        
        print(f"  WER: {metrics['wer']:.4f}, CER: {metrics['cer']:.4f}")
    
    return difficulty_results

def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Bengali ASR model")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--model_dir", default="./checkpoints", help="Model directory")
    parser.add_argument("--eval_all_stages", action="store_true", help="Evaluate all stages")
    parser.add_argument("--eval_by_difficulty", action="store_true", help="Evaluate by difficulty")
    
    args = parser.parse_args()
    
    if args.eval_all_stages:
        evaluate_all_stages(args.config, args.model_dir)
    
    if args.eval_by_difficulty:
        evaluate_by_difficulty(args.config)

if __name__ == "__main__":
    main()

