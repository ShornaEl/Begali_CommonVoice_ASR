#!/usr/bin/env python3
"""
Utility functions for model loading with better error handling
"""

import os
from pathlib import Path
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

def check_huggingface_auth():
    """Check if user is authenticated with HuggingFace"""
    try:
        from huggingface_hub import whoami
        user = whoami()
        print(f"✓ Authenticated as: {user['name']}")
        return True
    except Exception:
        print("✗ Not authenticated with HuggingFace")
        return False

def load_model_safe(model_name, cache_dir=None, local_files_only=False):
    """
    Safely load model with better error handling
    
    Args:
        model_name: Name of the model to load
        cache_dir: Cache directory for models
        local_files_only: Whether to use only local files
    
    Returns:
        processor, model tuple
    """
    # Check authentication if not using local files
    if not local_files_only:
        if not check_huggingface_auth():
            print("\n⚠ Warning: Not authenticated with HuggingFace")
            print("Some models may require authentication.")
            print("To login, run: huggingface-cli login")
            print("\nTrying to load model anyway...")
    
    try:
        print(f"Loading processor: {model_name}")
        processor = Wav2Vec2Processor.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only
        )
        
        print(f"Loading model: {model_name}")
        model = Wav2Vec2ForCTC.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only
        )
        
        return processor, model
        
    except (OSError, EnvironmentError, Exception) as e:
        # Re-raise to let the caller handle it with better error messages
        # The error handling is done in train_curriculum.py
        raise

def get_alternative_models():
    """Get list of alternative model names"""
    return [
        "facebook/wav2vec2-large-xlsr-53",
        "facebook/wav2vec2-base-960h",
        "facebook/wav2vec2-large-960h",
        "jonatasgrosman/wav2vec2-large-xlsr-53-bengali",
    ]

