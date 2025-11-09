#!/usr/bin/env python3
"""
Build a Bengali character-level tokenizer for Wav2Vec2
"""

import json
from pathlib import Path
from collections import Counter
from transformers import Wav2Vec2CTCTokenizer
import yaml

def build_bengali_tokenizer(data_dir="data_processed", output_dir="tokenizer", vocab_size=1000):
    """
    Build a Bengali character-level tokenizer from training data
    
    Args:
        data_dir: Directory containing processed data
        output_dir: Directory to save tokenizer
        vocab_size: Target vocabulary size
    """
    # Load training data
    data_file = Path(data_dir) / "train_stages.json"
    if not data_file.exists():
        raise FileNotFoundError(f"Training data not found at {data_file}")
    
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Collect all Bengali text
    all_text = []
    for stage_data in data.values():
        if isinstance(stage_data, list):
            for item in stage_data:
                if isinstance(item, dict) and 'sentence' in item:
                    all_text.append(item['sentence'])
        elif isinstance(stage_data, dict):
            # Handle nested structure
            for key, value in stage_data.items():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict) and 'sentence' in item:
                            all_text.append(item['sentence'])
    
    print(f"Loaded {len(all_text)} text samples")
    
    # Get all unique Bengali characters
    char_counter = Counter()
    for text in all_text:
        char_counter.update(text)
    
    # Sort by frequency
    sorted_chars = sorted(char_counter.items(), key=lambda x: x[1], reverse=True)
    
    # Build vocabulary: special tokens + Bengali characters
    vocab = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<unk>": 3,
        "|": 4,  # CTC blank token
    }
    
    # Add Bengali characters (most frequent first)
    next_id = len(vocab)
    for char, count in sorted_chars:
        if char not in vocab and char.strip():  # Skip whitespace-only
            vocab[char] = next_id
            next_id += 1
            if len(vocab) >= vocab_size:
                break
    
    # Add remaining common characters (space, punctuation, etc.)
    common_chars = [' ', '.', ',', '?', '!', ':', ';', '-', "'", '"', '(', ')', '[', ']', '{', '}']
    for char in common_chars:
        if char not in vocab:
            vocab[char] = next_id
            next_id += 1
    
    print(f"Built vocabulary with {len(vocab)} tokens")
    print(f"Top 20 most frequent characters: {sorted_chars[:20]}")
    
    # Create tokenizer config
    tokenizer_config = {
        "vocab": vocab,
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "word_delimiter_token": "|",
    }
    
    # Save tokenizer
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save vocab.json
    vocab_file = output_path / "vocab.json"
    with open(vocab_file, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    
    # Create tokenizer config
    tokenizer_config_file = output_path / "tokenizer_config.json"
    config = {
        "do_lower_case": False,
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "word_delimiter_token": "|",
        "tokenizer_class": "Wav2Vec2CTCTokenizer"
    }
    with open(tokenizer_config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)
    
    print(f"Tokenizer saved to {output_path}")
    return output_path

def load_bengali_tokenizer(tokenizer_dir):
    """Load the Bengali tokenizer"""
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(tokenizer_dir)
    return tokenizer

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data_processed")
    parser.add_argument("--output_dir", default="tokenizer")
    parser.add_argument("--vocab_size", type=int, default=1000)
    args = parser.parse_args()
    
    build_bengali_tokenizer(args.data_dir, args.output_dir, args.vocab_size)

