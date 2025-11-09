#!/usr/bin/env python3
"""
Step 0: Environment Setup
Create and activate a clean virtual environment.
Install required ASR libraries and dependencies.
Verify GPU availability for training acceleration.
"""

import subprocess
import sys
import os

def check_gpu():
    """Check GPU availability"""
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"✓ CUDA version: {torch.version.cuda}")
            print(f"✓ Number of GPUs: {torch.cuda.device_count()}")
            return True
        else:
            print("✗ GPU not available. Training will use CPU (slower).")
            return False
    except ImportError:
        print("✗ PyTorch not installed. Please install dependencies first.")
        return False

def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = [
        'transformers',
        'datasets',
        'torch',
        'torchaudio',
        'librosa',
        'soundfile',
        'jiwer',
        'pandas',
        'numpy',
        'bnunicodenormalizer',
        'tqdm'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} installed")
        except ImportError:
            print(f"✗ {package} NOT installed")
            missing_packages.append(package)
    
    return missing_packages

def install_dependencies():
    """Install dependencies from requirements.txt"""
    print("\nInstalling dependencies from requirements.txt...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("✗ Failed to install dependencies")
        return False

def main():
    print("=" * 60)
    print("Step 0: Environment Setup")
    print("=" * 60)
    
    # Check dependencies
    print("\n1. Checking dependencies...")
    missing = check_dependencies()
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        response = input("Install missing dependencies? (y/n): ")
        if response.lower() == 'y':
            install_dependencies()
        else:
            print("Please install dependencies manually: pip install -r requirements.txt")
            return
    
    # Check GPU
    print("\n2. Checking GPU availability...")
    has_gpu = check_gpu()
    
    print("\n" + "=" * 60)
    print("Environment Setup Complete!")
    print("=" * 60)
    if has_gpu:
        print("✓ Ready for GPU-accelerated training")
    else:
        print("⚠ CPU-only mode (training will be slower)")

if __name__ == "__main__":
    main()

