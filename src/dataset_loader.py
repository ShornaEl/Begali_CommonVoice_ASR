#!/usr/bin/env python3
"""
Step 5: Dataset Loader Design
Create a structured dataset class for loading audio and text.
Implement data batching and shuffling mechanisms.
Prepare collators for audio feature extraction and padding.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import json
from transformers import Wav2Vec2Processor
import yaml

# Handle both relative imports (when used as module) and absolute imports (when run directly)
try:
    from .text_preprocessing import BengaliTextPreprocessor
except ImportError:
    from text_preprocessing import BengaliTextPreprocessor

class BengaliASRDataset(Dataset):
    """Dataset class for Bengali ASR"""
    
    def __init__(self, data, processor, text_preprocessor, config, split='train'):
        """
        Initialize dataset
        
        Args:
            data: List of dictionaries or DataFrame with audio_path and sentence
            processor: Wav2Vec2Processor for audio preprocessing
            text_preprocessor: BengaliTextPreprocessor for text normalization
            config: Configuration dictionary
            split: Dataset split name
        """
        self.processor = processor
        self.text_preprocessor = text_preprocessor
        self.config = config
        self.split = split
        self.target_sampling_rate = config['features']['target_sampling_rate']
        
        # Convert data to list of dictionaries if it's a DataFrame
        if isinstance(data, pd.DataFrame):
            self.data = data.to_dict('records')
        else:
            self.data = data
        
        # Filter and preprocess text
        print(f"Preprocessing {len(self.data)} samples...")
        filtered_data = []
        for item in self.data:
            processed_text = self.text_preprocessor.process_sentence(item['sentence'])
            if processed_text:
                item['sentence'] = processed_text
                filtered_data.append(item)
        
        self.data = filtered_data
        print(f"After preprocessing: {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """Get a single sample"""
        item = self.data[idx]
        
        # Load audio
        audio_path = item['audio_path']
        try:
            # Load audio file
            audio, sampling_rate = sf.read(audio_path)
            
            # Resample if necessary
            if sampling_rate != self.target_sampling_rate:
                audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=self.target_sampling_rate)
            
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Truncate audio if too long (to save GPU memory)
            max_audio_length = self.config.get('features', {}).get('max_audio_length', 15.0)
            max_samples = int(max_audio_length * self.target_sampling_rate)
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            
            # Normalize audio
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio))
            
        except Exception as e:
            print(f"Error loading audio {audio_path}: {e}")
            # Return zero audio as fallback
            duration = 5.0  # 5 seconds default
            audio = np.zeros(int(self.target_sampling_rate * duration), dtype=np.float32)
        
        # Process text
        text = item['sentence']
        
        # Process audio with processor
        inputs = self.processor(
            audio,
            sampling_rate=self.target_sampling_rate,
            return_tensors="pt"
        )
        
        # Extract input_values and remove batch dimension
        input_values = inputs.input_values.squeeze(0)
        
        return {
            'input_values': input_values,
            'labels': text,
            'audio_path': audio_path,
            'duration': item.get('duration', 0.0),
            'difficulty_score': item.get('difficulty_score', 0.0)
        }

def collate_fn(batch, processor):
    """
    Collate function for batching
    
    Args:
        batch: List of samples from dataset
        processor: Wav2Vec2Processor for text tokenization
    """
    # Extract input values and text labels
    input_values = [item['input_values'] for item in batch]
    text_labels = [item['labels'] for item in batch]  # These are already text strings from dataset
    
    # Pad audio sequences
    max_length = max(iv.shape[0] for iv in input_values)
    padded_inputs = []
    attention_masks = []
    
    for iv in input_values:
        pad_length = max_length - iv.shape[0]
        if pad_length > 0:
            padded = torch.cat([iv, torch.zeros(pad_length)])
            mask = torch.cat([torch.ones(iv.shape[0]), torch.zeros(pad_length)])
        else:
            padded = iv
            mask = torch.ones(iv.shape[0])
        padded_inputs.append(padded)
        attention_masks.append(mask)
    
    # Stack tensors
    input_values = torch.stack(padded_inputs)
    attention_mask = torch.stack(attention_masks)
    
    # Tokenize text labels using the tokenizer directly
    # (as_target_processor is deprecated in newer transformers versions)
    # Set max_length to avoid truncation warning (512 tokens is reasonable for Bengali sentences)
    labels_batch = processor.tokenizer(
        text_labels,
        padding=True,
        truncation=True,
        max_length=512,  # Set max length to avoid warning
        return_tensors="pt"
    )
    
    labels = labels_batch.input_ids
    if processor.tokenizer.pad_token_id is not None:
        labels[labels == processor.tokenizer.pad_token_id] = -100  # Ignore padding in loss
    
    return {
        'input_values': input_values,
        'attention_mask': attention_mask,
        'labels': labels,
        'text_labels': text_labels  # Keep original text strings for evaluation
    }

def create_data_loader(data, processor, text_preprocessor, config, split='train', 
                      batch_size=8, shuffle=True, num_workers=4):
    """
    Create a DataLoader for the dataset
    
    Args:
        data: Data (list of dicts or DataFrame)
        processor: Wav2Vec2Processor
        text_preprocessor: BengaliTextPreprocessor
        config: Configuration dictionary
        split: Dataset split name
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
    """
    dataset = BengaliASRDataset(data, processor, text_preprocessor, config, split)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=config['system'].get('pin_memory', True),
        collate_fn=lambda batch: collate_fn(batch, processor)
    )
    
    return loader

def load_curriculum_stage(stage_num, split='train', data_dir='./data_processed', cumulative=True):
    """
    Load a specific curriculum stage
    
    Args:
        stage_num: Stage number (1, 2, 3, ...)
        split: Dataset split ('train', 'dev', 'test')
        data_dir: Directory containing processed data
        cumulative: If True, load cumulative data up to stage_num
    """
    # If data_dir is relative, look for it in the project root
    data_dir_path = Path(data_dir)
    if not data_dir_path.is_absolute():
        project_root = Path(__file__).parent.parent
        data_dir_path = project_root / data_dir
    data_file = data_dir_path / f"{split}_stages.json"
    
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if cumulative:
        stage_key = str(stage_num)
        if stage_key in data['cumulative_stages']:
            return pd.DataFrame(data['cumulative_stages'][stage_key])
    else:
        stage_key = str(stage_num)
        if stage_key in data['stages']:
            return pd.DataFrame(data['stages'][stage_key])
    
    raise ValueError(f"Stage {stage_num} not found in {split} data")

def test_dataset_loader():
    """Test the dataset loader"""
    # Load config from project root
    project_root = Path(__file__).parent.parent
    config_file = project_root / 'config.yaml'
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize processor
    model_name = config['model']['model_name']
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    
    # Initialize text preprocessor
    text_preprocessor = BengaliTextPreprocessor(config['text_preprocessing'])
    
    # Load a small sample of data
    try:
        stage_data = load_curriculum_stage(1, split='train', cumulative=False)
        print(f"Loaded stage 1 with {len(stage_data)} samples")
        
        # Create dataset
        dataset = BengaliASRDataset(
            stage_data.head(10),  # Just 10 samples for testing
            processor,
            text_preprocessor,
            config,
            split='train'
        )
        
        # Test loading a sample
        sample = dataset[0]
        print(f"Sample keys: {sample.keys()}")
        print(f"Input shape: {sample['input_values'].shape}")
        print(f"Label: {sample['labels']}")
        
        # Create dataloader
        loader = create_data_loader(
            stage_data.head(10),
            processor,
            text_preprocessor,
            config,
            split='train',
            batch_size=2,
            shuffle=False,
            num_workers=0
        )
        
        # Test batch
        batch = next(iter(loader))
        print(f"\nBatch keys: {batch.keys()}")
        print(f"Input values shape: {batch['input_values'].shape}")
        print(f"Labels shape: {batch['labels'].shape}")
        print("Dataset loader test passed!")
        
    except Exception as e:
        print(f"Error testing dataset loader: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_dataset_loader()

