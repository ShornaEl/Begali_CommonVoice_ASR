#!/usr/bin/env python3
"""
Steps 1-4: Dataset Preparation, Feature Extraction, Difficulty Scoring, and Curriculum Data Splitting
"""

import os
import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import yaml
from tqdm import tqdm
import json
from collections import Counter

class BengaliASRDataPreparation:
    def __init__(self, config_path="config.yaml"):
        """Initialize data preparation with configuration"""
        # If config_path is relative, look for it in the project root
        config_file = Path(config_path)
        if not config_file.is_absolute():
            # Look in parent directory (project root)
            project_root = Path(__file__).parent.parent
            config_file = project_root / config_path
        with open(config_file, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.dataset_config = self.config['dataset']
        self.features_config = self.config['features']
        self.text_config = self.config['text_preprocessing']
        self.curriculum_config = self.config['curriculum']
        
        # Setup paths (relative to project root)
        project_root = Path(__file__).parent.parent
        self.root_dir = Path(self.dataset_config['root_dir'])
        if not self.root_dir.is_absolute():
            self.root_dir = project_root / self.root_dir
        self.clips_dir = self.root_dir / self.dataset_config['clips_dir']
        self.train_file = self.root_dir / self.dataset_config['train_file']
        self.dev_file = self.root_dir / self.dataset_config['dev_file']
        self.test_file = self.root_dir / self.dataset_config['test_file']
        
        # Output paths (relative to project root)
        self.output_dir = project_root / "data_processed"
        self.output_dir.mkdir(exist_ok=True)
        
    def load_metadata(self, split='train'):
        """Step 1: Load metadata from TSV files"""
        print(f"\n{'='*60}")
        print(f"Step 1: Loading {split} metadata")
        print(f"{'='*60}")
        
        if split == 'train':
            file_path = self.train_file
        elif split == 'dev':
            file_path = self.dev_file
        elif split == 'test':
            file_path = self.test_file
        else:
            raise ValueError(f"Unknown split: {split}")
        
        print(f"Loading from: {file_path}")
        df = pd.read_csv(file_path, sep='\t')
        
        # Build full audio paths
        df['audio_path'] = df['path'].apply(
            lambda x: str(self.clips_dir / x) if pd.notna(x) else None
        )
        
        # Filter out rows with missing paths or sentences
        df = df.dropna(subset=['audio_path', 'sentence'])
        
        # Verify audio files exist
        print("Verifying audio files exist...")
        audio_exists = df['audio_path'].apply(os.path.exists)
        df = df[audio_exists].copy()
        
        print(f"Loaded {len(df)} samples")
        print(f"Columns: {df.columns.tolist()}")
        
        return df
    
    def extract_features(self, df, split='train'):
        """Step 2: Extract duration, word count, and speech rate"""
        print(f"\n{'='*60}")
        print(f"Step 2: Extracting features for {split} set")
        print(f"{'='*60}")
        
        durations = []
        word_counts = []
        speech_rates = []
        valid_indices = []
        
        print("Extracting features from audio files...")
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
            audio_path = row['audio_path']
            sentence = str(row['sentence'])
            
            try:
                # Extract audio duration
                duration = librosa.get_duration(path=audio_path)
                
                # Count words in sentence (Bengali words)
                # Split by whitespace and filter empty strings
                words = [w for w in sentence.split() if w.strip()]
                word_count = len(words)
                
                # Calculate speech rate (words per second)
                if duration > 0:
                    speech_rate = word_count / duration
                else:
                    speech_rate = 0.0
                
                # Filter based on constraints
                if (self.features_config['min_duration'] <= duration <= self.features_config['max_duration'] and
                    self.text_config['min_words'] <= word_count <= self.text_config['max_words']):
                    durations.append(duration)
                    word_counts.append(word_count)
                    speech_rates.append(speech_rate)
                    valid_indices.append(idx)
                    
            except Exception as e:
                # Skip corrupted audio files
                if idx % 1000 == 0:  # Print warning every 1000 files
                    print(f"Warning: Skipped audio file {audio_path}: {e}")
                continue
        
        # Create feature dataframe
        feature_df = df.loc[valid_indices].copy()
        feature_df['duration'] = durations
        feature_df['word_count'] = word_counts
        feature_df['speech_rate'] = speech_rates
        
        print(f"\nFeature Statistics for {split}:")
        print(f"  Total samples: {len(feature_df)}")
        print(f"  Duration - Mean: {np.mean(durations):.2f}s, Std: {np.std(durations):.2f}s")
        print(f"  Word Count - Mean: {np.mean(word_counts):.2f}, Std: {np.std(word_counts):.2f}")
        print(f"  Speech Rate - Mean: {np.mean(speech_rates):.2f} wps, Std: {np.std(speech_rates):.2f} wps")
        
        return feature_df
    
    def compute_difficulty_score(self, df):
        """Step 3: Compute difficulty scores based on duration and speech rate"""
        print(f"\n{'='*60}")
        print("Step 3: Computing difficulty scores")
        print(f"{'='*60}")
        
        # Normalize features to [0, 1] range
        duration_norm = (df['duration'] - df['duration'].min()) / (df['duration'].max() - df['duration'].min() + 1e-8)
        speech_rate_norm = (df['speech_rate'] - df['speech_rate'].min()) / (df['speech_rate'].max() - df['speech_rate'].min() + 1e-8)
        
        # Compute difficulty score
        # Higher duration = more difficult (longer sentences)
        # Higher speech rate = more difficult (faster speech)
        # Combined difficulty score
        if self.curriculum_config['difficulty_metric'] == 'duration':
            difficulty_score = duration_norm
        elif self.curriculum_config['difficulty_metric'] == 'speech_rate':
            difficulty_score = speech_rate_norm
        else:  # combined
            # Weighted combination (can adjust weights)
            difficulty_score = 0.5 * duration_norm + 0.5 * speech_rate_norm
        
        df['difficulty_score'] = difficulty_score
        
        # Sort by difficulty
        df = df.sort_values('difficulty_score').reset_index(drop=True)
        
        print(f"Difficulty score statistics:")
        print(f"  Min: {df['difficulty_score'].min():.4f}")
        print(f"  Max: {df['difficulty_score'].max():.4f}")
        print(f"  Mean: {df['difficulty_score'].mean():.4f}")
        print(f"  Median: {df['difficulty_score'].median():.4f}")
        
        return df
    
    def split_curriculum_stages(self, df):
        """Step 4: Split data into curriculum stages based on difficulty"""
        print(f"\n{'='*60}")
        print("Step 4: Splitting data into curriculum stages")
        print(f"{'='*60}")
        
        num_stages = self.curriculum_config['num_stages']
        thresholds = self.curriculum_config['thresholds']
        
        # Ensure we have enough thresholds
        if len(thresholds) < num_stages:
            # Generate equal percentile thresholds
            thresholds = np.linspace(0, 1, num_stages + 1)[:-1].tolist()
        
        stages = {}
        total_samples = len(df)
        
        for stage_idx in range(num_stages):
            start_percentile = thresholds[stage_idx]
            if stage_idx < len(thresholds) - 1:
                end_percentile = thresholds[stage_idx + 1]
            else:
                end_percentile = 1.0
            
            start_idx = int(start_percentile * total_samples)
            end_idx = int(end_percentile * total_samples)
            
            stage_df = df.iloc[start_idx:end_idx].copy()
            stage_df['stage'] = stage_idx + 1
            stage_df['cumulative'] = False  # Will be set to True during training
            
            stages[stage_idx + 1] = stage_df
            
            print(f"\nStage {stage_idx + 1} ({start_percentile:.0%} - {end_percentile:.0%}):")
            print(f"  Samples: {len(stage_df)}")
            print(f"  Difficulty range: {stage_df['difficulty_score'].min():.4f} - {stage_df['difficulty_score'].max():.4f}")
            print(f"  Avg duration: {stage_df['duration'].mean():.2f}s")
            print(f"  Avg speech rate: {stage_df['speech_rate'].mean():.2f} wps")
            print(f"  Avg word count: {stage_df['word_count'].mean():.2f}")
        
        return stages
    
    def create_cumulative_splits(self, stages):
        """Create cumulative splits for curriculum learning"""
        cumulative_splits = {}
        for stage_num in sorted(stages.keys()):
            # Combine all stages up to current stage
            cumulative_df = pd.concat([stages[i] for i in range(1, stage_num + 1)], ignore_index=True)
            cumulative_df['cumulative'] = True
            cumulative_splits[stage_num] = cumulative_df
            print(f"Cumulative Stage {stage_num}: {len(cumulative_df)} samples")
        return cumulative_splits
    
    def save_processed_data(self, stages, cumulative_splits, split='train'):
        """Save processed data to disk"""
        output_file = self.output_dir / f"{split}_stages.json"
        
        # Convert DataFrames to dictionaries for JSON serialization
        stages_dict = {}
        for stage_num, df in stages.items():
            stages_dict[str(stage_num)] = df.to_dict('records')
        
        cumulative_dict = {}
        for stage_num, df in cumulative_splits.items():
            cumulative_dict[str(stage_num)] = df.to_dict('records')
        
        data = {
            'stages': stages_dict,
            'cumulative_stages': cumulative_dict,
            'num_stages': len(stages),
            'total_samples': sum(len(df) for df in stages.values())
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\nSaved processed data to: {output_file}")
        
        # Also save as CSV for each stage
        for stage_num, df in stages.items():
            csv_file = self.output_dir / f"{split}_stage_{stage_num}.csv"
            df.to_csv(csv_file, index=False, encoding='utf-8')
            print(f"  Stage {stage_num} CSV: {csv_file}")
    
    def process_dataset(self, split='train'):
        """Complete data processing pipeline"""
        # Step 1: Load metadata
        df = self.load_metadata(split)
        
        # Step 2: Extract features
        df = self.extract_features(df, split)
        
        # Step 3: Compute difficulty scores
        df = self.compute_difficulty_score(df)
        
        # Step 4: Split into curriculum stages
        stages = self.split_curriculum_stages(df)
        
        # Create cumulative splits
        cumulative_splits = self.create_cumulative_splits(stages)
        
        # Save processed data
        self.save_processed_data(stages, cumulative_splits, split)
        
        return stages, cumulative_splits

def main():
    """Main function to run data preparation"""
    preparer = BengaliASRDataPreparation()
    
    # Process train, dev, and test sets
    print("Processing training set...")
    train_stages, train_cumulative = preparer.process_dataset('train')
    
    print("\n\nProcessing development set...")
    dev_stages, dev_cumulative = preparer.process_dataset('dev')
    
    print("\n\nProcessing test set...")
    test_stages, test_cumulative = preparer.process_dataset('test')
    
    print("\n" + "="*60)
    print("Data Preparation Complete!")
    print("="*60)

if __name__ == "__main__":
    main()

