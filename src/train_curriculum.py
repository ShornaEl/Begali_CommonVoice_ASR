#!/usr/bin/env python3
"""
Step 7: Curriculum-Based Training
Start training using the easy subset first.
Gradually introduce the medium and then hard subsets.
Continue fine-tuning cumulatively.
Save model checkpoints after each stage.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor
)
import yaml
import json
from pathlib import Path
from tqdm import tqdm
import os
from datetime import datetime

# Handle both relative imports (when used as module) and absolute imports (when run directly)
try:
    from .dataset_loader import create_data_loader, load_curriculum_stage
    from .text_preprocessing import BengaliTextPreprocessor
except ImportError:
    from dataset_loader import create_data_loader, load_curriculum_stage
    from text_preprocessing import BengaliTextPreprocessor

class CurriculumTrainer:
    """Trainer for curriculum learning"""
    
    def __init__(self, config_path="config.yaml"):
        """Initialize curriculum trainer"""
        # If config_path is relative, look for it in the project root
        config_file = Path(config_path)
        if not config_file.is_absolute():
            # Look in parent directory (project root)
            project_root = Path(__file__).parent.parent
            config_file = project_root / config_path
        with open(config_file, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_config = self.config['model']
        self.training_config = self.config['training']
        self.curriculum_config = self.config['curriculum']
        self.system_config = self.config['system']
        
        # Ensure numeric values are properly converted (YAML might read "3e-4" as string)
        # Fix learning_rate (common issue with scientific notation in YAML)
        if 'learning_rate' in self.training_config:
            lr = self.training_config['learning_rate']
            if isinstance(lr, str):
                try:
                    self.training_config['learning_rate'] = float(lr)
                except (ValueError, TypeError):
                    print(f"Warning: Could not convert learning_rate '{lr}' to float, using default 3e-4")
                    self.training_config['learning_rate'] = 3e-4
        
        # Fix other numeric training config values
        numeric_int_fields = ['warmup_steps', 'num_epochs_per_stage', 'batch_size', 
                             'gradient_accumulation_steps', 'save_steps', 'eval_steps', 'logging_steps']
        for field in numeric_int_fields:
            if field in self.training_config:
                val = self.training_config[field]
                if isinstance(val, str):
                    try:
                        self.training_config[field] = int(val)
                    except ValueError:
                        print(f"Warning: Could not convert {field} '{val}' to int, using default")
        
        numeric_float_fields = ['max_grad_norm']
        for field in numeric_float_fields:
            if field in self.training_config:
                val = self.training_config[field]
                if isinstance(val, str):
                    try:
                        self.training_config[field] = float(val)
                    except ValueError:
                        print(f"Warning: Could not convert {field} '{val}' to float, using default")
        
        # Setup paths (relative to project root)
        project_root = Path(__file__).parent.parent
        output_dir_path = Path(self.training_config['output_dir'])
        if not output_dir_path.is_absolute():
            self.output_dir = project_root / output_dir_path
        else:
            self.output_dir = output_dir_path
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seed
        torch.manual_seed(self.system_config['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.system_config['seed'])
        
        # Initialize processor and model
        print("Loading processor and model...")
        model_name = self.model_config['model_name']
        cache_dir = self.model_config.get('cache_dir', None)
        local_files_only = self.model_config.get('local_files_only', False)
        
        # Check if Bengali tokenizer exists
        tokenizer_path = project_root / "tokenizer"
        use_bengali_tokenizer = tokenizer_path.exists() and (tokenizer_path / "vocab.json").exists()
        
        # Handle cache directory path
        if cache_dir:
            cache_path = Path(cache_dir)
            if not cache_path.is_absolute():
                cache_path = project_root / cache_path
            cache_dir = str(cache_path)
            cache_path.mkdir(parents=True, exist_ok=True)
        
        try:
            if use_bengali_tokenizer:
                print("✓ Found Bengali tokenizer, using it instead of default tokenizer")
                
                # Load Bengali tokenizer
                bengali_tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(str(tokenizer_path))
                print(f"Bengali tokenizer vocab size: {len(bengali_tokenizer)}")
                
                # Load feature extractor from base model
                feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only
                )
                
                # Create processor with Bengali tokenizer
                self.processor = Wav2Vec2Processor(
                    feature_extractor=feature_extractor,
                    tokenizer=bengali_tokenizer
                )
                
                # Load model and update vocabulary
                print(f"Loading model: {model_name}")
                self.model = Wav2Vec2ForCTC.from_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    ctc_loss_reduction="mean",
                    pad_token_id=bengali_tokenizer.pad_token_id if bengali_tokenizer.pad_token_id is not None else 0
                )
                
                # Resize CTC head to match Bengali tokenizer vocabulary
                old_vocab_size = self.model.config.vocab_size
                new_vocab_size = len(bengali_tokenizer)
                print(f"Resizing CTC head: {old_vocab_size} -> {new_vocab_size}")
                
                # Wav2Vec2ForCTC doesn't support resize_token_embeddings, so we manually resize the CTC head
                old_lm_head = self.model.lm_head
                hidden_size = old_lm_head.weight.shape[1]
                
                # Create new CTC head with correct vocabulary size
                new_lm_head = nn.Linear(hidden_size, new_vocab_size)
                
                # Copy old weights if vocab size increased
                if old_vocab_size < new_vocab_size:
                    # Initialize new embeddings with old ones (for overlapping tokens)
                    with torch.no_grad():
                        new_lm_head.weight[:old_vocab_size] = old_lm_head.weight
                        # Initialize new tokens with small random values
                        nn.init.normal_(new_lm_head.weight[old_vocab_size:], mean=0.0, std=0.02)
                        if old_lm_head.bias is not None:
                            new_lm_head.bias[:old_vocab_size] = old_lm_head.bias
                            nn.init.zeros_(new_lm_head.bias[old_vocab_size:])
                else:
                    # If shrinking, just take the first new_vocab_size tokens
                    with torch.no_grad():
                        new_lm_head.weight = old_lm_head.weight[:new_vocab_size]
                        if old_lm_head.bias is not None:
                            new_lm_head.bias = old_lm_head.bias[:new_vocab_size]
                
                # Replace the CTC head
                self.model.lm_head = new_lm_head
                self.model.config.vocab_size = new_vocab_size
                print(f"✓ Model vocabulary updated to {new_vocab_size} tokens")
            else:
                # Use default tokenizer (fallback)
                print("⚠ Bengali tokenizer not found, using default tokenizer")
                print("⚠ WARNING: Default tokenizer may not support Bengali properly!")
                print("⚠ Run: python src/build_bengali_tokenizer.py to create Bengali tokenizer")
                
                # Try to use model_utils for better error handling
                try:
                    from .model_utils import load_model_safe
                    self.processor, self.model = load_model_safe(
                        model_name,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only
                    )
                except ImportError:
                    # Fallback to direct loading
                    print(f"Loading model: {model_name}")
                    self.processor = Wav2Vec2Processor.from_pretrained(
                        model_name,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only
                    )
                    
                    self.model = Wav2Vec2ForCTC.from_pretrained(
                        model_name,
                        cache_dir=cache_dir,
                        local_files_only=local_files_only,
                        ctc_loss_reduction="mean",
                        pad_token_id=self.processor.tokenizer.pad_token_id if self.processor.tokenizer.pad_token_id is not None else 0
                    )
                
                # Resize token embeddings if needed
                if len(self.processor.tokenizer) != self.model.config.vocab_size:
                    self.model.resize_token_embeddings(len(self.processor.tokenizer))
                
        except Exception as e:
            error_msg = str(e)
            print(f"\n{'='*60}")
            print("MODEL LOADING ERROR")
            print(f"{'='*60}")
            print(f"Error: {error_msg}")
            print(f"\nAttempted model: {model_name}")
            
            if "401" in error_msg or "Unauthorized" in error_msg or "Invalid credentials" in error_msg:
                print("\n" + "="*60)
                print("🔐 AUTHENTICATION REQUIRED")
                print("="*60)
                print("\nHuggingFace requires authentication to download models.")
                print("\n📋 QUICK FIX (3 steps):")
                print("\n1. Get your token:")
                print("   → https://huggingface.co/settings/tokens")
                print("   → Click 'New token' → Select 'Read' → Copy token")
                print("\n2. Login:")
                print("   → huggingface-cli login")
                print("   → Paste your token when prompted")
                print("\n3. Run training again:")
                print("   → python main.py --step 7")
                print("\n" + "="*60)
                print("\n📚 For detailed help, see: QUICK_FIX.md")
                print("\n💡 Alternative: If you have the model downloaded locally,")
                print("   set 'local_files_only: true' in config.yaml")
                
            elif "404" in error_msg or "Not Found" in error_msg or "not a valid model identifier" in error_msg:
                print("\n❌ MODEL NOT FOUND")
                print("\nThe model name might be incorrect or the repository doesn't exist.")
                print("\nTry these models in config.yaml:")
                print("  - facebook/wav2vec2-base-960h")
                print("  - facebook/wav2vec2-large-960h")
                print("  - facebook/wav2vec2-large-xlsr-53")
                print("\nNote: You still need to login to HuggingFace first!")
                
            else:
                print("\n💡 TROUBLESHOOTING:")
                print("1. Login to HuggingFace: huggingface-cli login")
                print("2. Check your internet connection")
                print("3. Verify the model name in config.yaml")
                print("4. See QUICK_FIX.md for detailed instructions")
            
            raise
        
        # Freeze feature extractor (optional, can unfreeze for fine-tuning)
        # self.model.freeze_feature_extractor()
        
        # Initialize text preprocessor
        self.text_preprocessor = BengaliTextPreprocessor(self.config['text_preprocessing'])
        
        # Move model to GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Clear GPU cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.model.to(self.device)
        
        # Enable gradient checkpointing to save memory (if supported)
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()
            print("✓ Gradient checkpointing enabled")
        
        # Setup mixed precision training if enabled
        self.use_mixed_precision = self.training_config.get('use_mixed_precision', False)
        if self.use_mixed_precision and self.device.type == 'cuda':
            try:
                # Use new API if available
                self.scaler = torch.amp.GradScaler('cuda')
            except AttributeError:
                # Fallback to old API
                self.scaler = torch.cuda.amp.GradScaler()
            print("✓ Mixed precision training enabled")
        else:
            self.scaler = None
        
        print(f"Model loaded on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_stage_manual(self, train_loader, eval_loader, stage_num, output_dir):
        """Manual training loop for a curriculum stage"""
        from torch.optim import AdamW
        from transformers import get_linear_schedule_with_warmup
        
        # Setup optimizer
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.training_config['learning_rate'],
            weight_decay=0.01
        )
        
        # Setup scheduler
        num_training_steps = len(train_loader) * self.training_config['num_epochs_per_stage']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.training_config['warmup_steps'],
            num_training_steps=num_training_steps
        )
        
        # Training loop
        self.model.train()
        global_step = 0
        best_eval_wer = float('inf')
        
        for epoch in range(self.training_config['num_epochs_per_stage']):
            print(f"\nEpoch {epoch + 1}/{self.training_config['num_epochs_per_stage']}")
            
            epoch_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Training")
            
            # Initialize optimizer state properly
            optimizer.zero_grad()
            steps_since_update = 0
            
            for batch_idx, batch in enumerate(progress_bar):
                # Move batch to device
                input_values = batch['input_values'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass with mixed precision if enabled
                if self.use_mixed_precision and self.scaler is not None:
                    try:
                        autocast_context = torch.amp.autocast('cuda')
                    except AttributeError:
                        autocast_context = torch.cuda.amp.autocast()
                    with autocast_context:
                        outputs = self.model(
                            input_values=input_values,
                            attention_mask=attention_mask,
                            labels=labels
                        )
                        loss = outputs.loss
                        # Scale loss for gradient accumulation
                        loss = loss / self.training_config['gradient_accumulation_steps']
                    
                    # Backward pass with scaling
                    self.scaler.scale(loss).backward()
                else:
                    # Standard forward/backward pass
                    outputs = self.model(
                        input_values=input_values,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    loss = outputs.loss
                    # Scale loss for gradient accumulation
                    loss = loss / self.training_config['gradient_accumulation_steps']
                    loss.backward()
                
                # Update weights (with gradient accumulation)
                steps_since_update += 1
                if steps_since_update >= self.training_config['gradient_accumulation_steps']:
                    # Clip and update gradients
                    if self.use_mixed_precision and self.scaler is not None:
                        # Clip gradients
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.training_config['max_grad_norm']
                        )
                        # Optimizer step (must be before scheduler)
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        # Clip gradients
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.training_config['max_grad_norm']
                        )
                        # Optimizer step (must be before scheduler)
                        optimizer.step()
                    
                    # Scheduler step after optimizer (fixes PyTorch warning)
                    scheduler.step()
                    optimizer.zero_grad()
                    steps_since_update = 0
                
                # Accumulate loss (multiply by accumulation steps to get true loss)
                true_loss = loss.item() * self.training_config['gradient_accumulation_steps']
                epoch_loss += true_loss
                global_step += 1
                
                # Clear cache periodically to avoid OOM
                if global_step % 50 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Update progress bar (show true loss, not scaled)
                progress_bar.set_postfix({'loss': f'{true_loss:.2f}'})
                
                # Evaluate periodically
                if global_step % self.training_config['eval_steps'] == 0:
                    eval_metrics = self.evaluate_stage(eval_loader)
                    print(f"Step {global_step}: Eval WER={eval_metrics['wer']:.4f}, CER={eval_metrics['cer']:.4f}")
                    
                    # Save best model
                    if eval_metrics['wer'] < best_eval_wer:
                        best_eval_wer = eval_metrics['wer']
                        model_save_path = output_dir / "best_model"
                        model_save_path.mkdir(parents=True, exist_ok=True)
                        self.model.save_pretrained(str(model_save_path))
                        self.processor.save_pretrained(str(model_save_path))
                        print(f"Saved best model (WER={best_eval_wer:.4f}) to {model_save_path}")
            
            avg_loss = epoch_loss / len(train_loader)
            print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
        
        return str(output_dir / "best_model"), best_eval_wer
    
    def evaluate_stage(self, eval_loader):
        """Evaluate model on a dataset"""
        self.model.eval()
        all_predictions = []
        all_references = []
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating"):
                input_values = batch['input_values'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels']
                
                # Get predictions
                logits = self.model(input_values, attention_mask=attention_mask).logits
                pred_ids = torch.argmax(logits, dim=-1)
                
                # Decode predictions
                pred_str = self.processor.batch_decode(pred_ids)
                
                # Decode labels (handle -100 padding tokens)
                if isinstance(labels, torch.Tensor):
                    labels_for_decode = labels.clone()
                    if self.processor.tokenizer.pad_token_id is not None:
                        labels_for_decode[labels_for_decode == -100] = self.processor.tokenizer.pad_token_id
                    label_str = self.processor.batch_decode(labels_for_decode, group_tokens=False)
                else:
                    # Labels might already be text strings
                    label_str = labels if isinstance(labels, list) else [labels]
                
                all_predictions.extend(pred_str)
                all_references.extend(label_str)
        
        # Calculate metrics
        from jiwer import wer, cer
        wer_score = wer(all_references, all_predictions)
        cer_score = cer(all_references, all_predictions)
        
        self.model.train()
        
        return {'wer': wer_score, 'cer': cer_score}
    
    def train_stage(self, stage_num, prev_model_path=None):
        """Train on a specific curriculum stage"""
        print(f"\n{'='*60}")
        print(f"Training Stage {stage_num}")
        print(f"{'='*60}")
        
        # Load previous model if continuing from previous stage
        if prev_model_path and os.path.exists(prev_model_path):
            print(f"Loading model from previous stage: {prev_model_path}")
            self.model = Wav2Vec2ForCTC.from_pretrained(prev_model_path)
            self.model.to(self.device)
        
        # Load training data for this stage (cumulative)
        print(f"Loading cumulative training data up to stage {stage_num}...")
        train_data = load_curriculum_stage(
            stage_num,
            split='train',
            cumulative=True
        )
        print(f"Training samples: {len(train_data)}")
        
        # Load validation data
        print("Loading validation data...")
        dev_data = load_curriculum_stage(
            1,  # Use all dev data for validation
            split='dev',
            cumulative=True
        )
        print(f"Validation samples: {len(dev_data)}")
        
        # Create data loaders
        train_loader = create_data_loader(
            train_data,
            self.processor,
            self.text_preprocessor,
            self.config,
            split='train',
            batch_size=self.training_config['batch_size'],
            shuffle=True,
            num_workers=self.system_config.get('num_workers', 4)
        )
        
        eval_loader = create_data_loader(
            dev_data,
            self.processor,
            self.text_preprocessor,
            self.config,
            split='dev',
            batch_size=self.training_config['batch_size'],
            shuffle=False,
            num_workers=self.system_config.get('num_workers', 4)
        )
        
        # Create stage output directory
        stage_dir = self.output_dir / f"stage_{stage_num}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        
        # Train using manual training loop
        print(f"\nStarting training for stage {stage_num}...")
        model_save_path, best_eval_wer = self.train_stage_manual(
            train_loader, eval_loader, stage_num, stage_dir
        )
        
        # Final evaluation
        print("\nFinal evaluation on validation set...")
        eval_results = self.evaluate_stage(eval_loader)
        eval_results['eval_wer'] = eval_results['wer']
        eval_results['eval_cer'] = eval_results['cer']
        
        print(f"\nStage {stage_num} training complete!")
        print(f"Best WER: {best_eval_wer:.4f}")
        print(f"Final WER: {eval_results['wer']:.4f}")
        print(f"Final CER: {eval_results['cer']:.4f}")
        print(f"Model saved to: {model_save_path}")
        
        # Save final model
        final_model_path = stage_dir / "final_model"
        final_model_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(final_model_path))
        self.processor.save_pretrained(str(final_model_path))
        
        # Save training metrics
        metrics_file = stage_dir / "metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump({
                'best_eval_wer': best_eval_wer,
                'eval_results': eval_results
            }, f, indent=2)
        
        return str(final_model_path), eval_results
    
    def train_curriculum(self):
        """Train using curriculum learning across all stages"""
        print("="*60)
        print("Curriculum Learning Training")
        print("="*60)
        
        num_stages = self.curriculum_config['num_stages']
        prev_model_path = None
        stage_results = []
        start_stage = 1
        
        # Check if there's existing progress
        progress_file = self.output_dir / "training_progress.json"
        
        if progress_file.exists():
            try:
                with open(progress_file, 'r') as f:
                    stage_results = json.load(f)
                
                if stage_results:
                    # Find the last completed stage
                    # A stage is considered complete if it has a final_model directory
                    completed_stages = []
                    for result in stage_results:
                        stage_num = result['stage']
                        # Check if final_model exists for this stage
                        stage_final_model = self.output_dir / f"stage_{stage_num}" / "final_model"
                        if stage_final_model.exists() and (stage_final_model / "model.safetensors").exists():
                            completed_stages.append(stage_num)
                        elif stage_final_model.exists() and (stage_final_model / "pytorch_model.bin").exists():
                            completed_stages.append(stage_num)
                    
                    if completed_stages:
                        last_completed = max(completed_stages)
                        
                        # Check if all stages are complete
                        if last_completed >= num_stages:
                            print(f"✓ All {num_stages} stages already completed!")
                            print(f"Final model available at: {stage_results[-1]['model_path']}")
                            return stage_results
                        
                        # Resume from next stage
                        start_stage = last_completed + 1
                        
                        # Find the model path from the last completed stage
                        prev_model_path = None
                        for result in stage_results:
                            if result['stage'] == last_completed:
                                prev_model_path = result['model_path']
                                break
                        
                        # Verify the model path exists, or try fallback
                        if not prev_model_path or not os.path.exists(prev_model_path):
                            # Fallback: try to find the final_model for the last completed stage
                            fallback_path = self.output_dir / f"stage_{last_completed}" / "final_model"
                            if fallback_path.exists():
                                prev_model_path = str(fallback_path)
                            else:
                                print(f"Warning: Model path for stage {last_completed} not found.")
                                print(f"Starting from Stage 1 instead.")
                                start_stage = 1
                                prev_model_path = None
                                stage_results = []
                        
                        print(f"\n{'='*60}")
                        print(f"RESUMING TRAINING")
                        print(f"{'='*60}")
                        print(f"✓ Last completed stage: {last_completed}")
                        print(f"✓ Resuming from Stage {start_stage}")
                        print(f"✓ Loading model from: {prev_model_path}")
                        print(f"{'='*60}\n")
                    else:
                        print("No completed stages found in progress file. Starting from Stage 1.")
                        stage_results = []
            except (json.JSONDecodeError, KeyError, Exception) as e:
                print(f"Warning: Could not parse progress file: {e}")
                print("Starting from Stage 1.")
                stage_results = []
        else:
            print("No previous progress found. Starting from Stage 1.")
        
        # Continue training from start_stage
        for stage_num in range(start_stage, num_stages + 1):
            print(f"\n\n{'='*80}")
            print(f"Stage {stage_num}/{num_stages}")
            print(f"{'='*80}")
            
            # Train on current stage
            model_path, eval_results = self.train_stage(stage_num, prev_model_path)
            prev_model_path = model_path
            
            # Update or append results for this stage
            # Remove any existing entry for this stage (in case of re-training)
            stage_results = [r for r in stage_results if r['stage'] != stage_num]
            stage_results.append({
                'stage': stage_num,
                'model_path': model_path,
                'eval_results': eval_results
            })
            
            # Save progress after each stage (in case of interruption)
            with open(progress_file, 'w') as f:
                json.dump(stage_results, f, indent=2)
            
            print(f"✓ Progress saved. Stage {stage_num} complete.")
        
        # Save final model
        final_model_path = self.output_dir / "final_model"
        if prev_model_path:
            print(f"\nSaving final model to: {final_model_path}")
            self.model = Wav2Vec2ForCTC.from_pretrained(prev_model_path)
            self.model.save_pretrained(str(final_model_path))
            self.processor.save_pretrained(str(final_model_path))
        
        print("\n" + "="*60)
        print("Curriculum Learning Training Complete!")
        print("="*60)
        
        return stage_results

def main():
    """Main training function"""
    trainer = CurriculumTrainer()
    results = trainer.train_curriculum()
    
    print("\nTraining Summary:")
    for result in results:
        print(f"Stage {result['stage']}: WER = {result['eval_results'].get('eval_wer', 'N/A')}")

if __name__ == "__main__":
    main()

