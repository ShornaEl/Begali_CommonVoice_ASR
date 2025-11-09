# Bengali ASR Curriculum Learning - Complete Guide

## Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Installation](#installation)
4. [Project Structure](#project-structure)
5. [Configuration](#configuration)
6. [Step-by-Step Execution](#step-by-step-execution)
7. [Understanding the Steps](#understanding-the-steps)
8. [Output Structure](#output-structure)
9. [Model Inference](#model-inference)
10. [Troubleshooting](#troubleshooting)
11. [Technical Details](#technical-details)

---

## Overview

This project implements a **curriculum learning-based Automatic Speech Recognition (ASR) system** for Bengali using the Common Voice dataset and Wav2Vec2.0-XLSR model.

### Key Features
- **Curriculum Learning**: Progressive training from easy to hard samples across 5 stages
- **Feature Extraction**: Duration, word count, and speech rate analysis
- **Difficulty Scoring**: Automatic categorization of samples by complexity
- **Cumulative Training**: Each stage includes all previous stages
- **Comprehensive Evaluation**: WER and CER metrics
- **Visualization**: Training curves and performance analysis
- **Model Deployment**: Inference script generation

### Curriculum Learning Stages
1. **Stage 1**: Easiest 20% (short duration, slow speech rate)
2. **Stage 2**: 20-40% (moderately easy)
3. **Stage 3**: 40-60% (medium difficulty)
4. **Stage 4**: 60-80% (moderately hard)
5. **Stage 5**: Hardest 20% (long duration, fast speech rate)

---

## Prerequisites

### System Requirements
- **Python**: 3.8 or higher (tested with Python 3.12)
- **RAM**: 8GB minimum, 16GB recommended
- **Disk**: 50GB+ for datasets and models
- **GPU**: CUDA-capable GPU recommended (CPU will work but slowly)

### Software Requirements
- Python 3.8+
- CUDA-capable GPU (optional but recommended)
- Common Voice Bengali dataset extracted in project directory

---

## Installation

### Step 1: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Step 2: Install PyTorch

**For CPU only:**
```bash
pip install torch torchaudio
```

**For CUDA 11.8:**
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1:**
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Visit [pytorch.org](https://pytorch.org/get-started/locally/) for the latest installation instructions.

### Step 3: Install Project Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python setup_environment.py
```

This will:
- Check GPU availability
- Verify all dependencies are installed
- Display system information

### Optional Dependencies

If you need additional features:

```bash
# Experiment tracking with Weights & Biases
pip install wandb

# Audio enhancement
pip install noisereduce webrtcvad

# Speaker diarization
pip install pyannote.audio

# String distance metrics
pip install editdistance
```

---

## Project Structure

```
BengaliASR/
├── config.yaml                 # Configuration file
├── main.py                     # Main orchestration script
├── requirements.txt            # Python dependencies
├── GUIDE.md                    # This file
└── src/                        # Source code directory
    ├── __init__.py             # Package initialization
    ├── setup_environment.py    # Step 0: Environment setup
    ├── data_preparation.py     # Steps 1-4: Data preparation
    ├── text_preprocessing.py   # Step 9: Text preprocessing
    ├── dataset_loader.py       # Step 5: Dataset loader
    ├── train_curriculum.py     # Steps 6-7: Curriculum training
    ├── evaluation.py           # Step 8: Evaluation
    ├── save_model.py           # Step 10: Model saving
    └── analysis_reporting.py   # Step 11: Analysis and reporting
```

---

## Configuration

Edit `config.yaml` to customize your setup:

### Dataset Paths
```yaml
dataset:
  root_dir: "CommonVoice_Bengali_23_0/cv-corpus-23.0-2025-09-05/bn"
  clips_dir: "clips"
  train_file: "train.tsv"
  dev_file: "dev.tsv"
  test_file: "test.tsv"
```

### Model Configuration
```yaml
model:
  model_name: "facebook/wav2vec2-xlsr-53"
  cache_dir: "./model_cache"
```

### Training Parameters
```yaml
training:
  output_dir: "./checkpoints"
  num_epochs_per_stage: 3
  batch_size: 8              # Reduce if out of memory
  learning_rate: 3e-4
  warmup_steps: 500
  gradient_accumulation_steps: 4
```

### Curriculum Learning
```yaml
curriculum:
  num_stages: 5
  difficulty_metric: "combined"  # Options: "duration", "speech_rate", "combined"
  thresholds:
    - 0.0   # Stage 1: Easiest 20%
    - 0.2   # Stage 2: 20-40%
    - 0.4   # Stage 3: 40-60%
    - 0.6   # Stage 4: 60-80%
    - 0.8   # Stage 5: Hardest 20%
```

---

## Step-by-Step Execution

### Quick Start: Run All Steps

```bash
python main.py --all
```

This will execute all steps in sequence:
1. Environment setup
2. Data preparation
3. Training
4. Evaluation
5. Model saving
6. Analysis

### Individual Steps

#### Step 0: Environment Setup
```bash
python main.py --step 0
```
**What it does:**
- Checks GPU availability
- Verifies all dependencies
- Displays system information

**Expected time:** 1-2 minutes

---

#### Steps 1-4: Data Preparation
```bash
python main.py --step 1-4
```

**What it does:**
- **Step 1**: Loads Common Voice dataset metadata
- **Step 2**: Extracts features (duration, word count, speech rate)
- **Step 3**: Computes difficulty scores
- **Step 4**: Splits data into 5 curriculum stages

**Before running:**
- Ensure Common Voice dataset is extracted
- Verify dataset path in `config.yaml`
- Check that `clips/` directory exists

**Verify dataset:**
```bash
ls CommonVoice_Bengali_23_0/cv-corpus-23.0-2025-09-05/bn/
```

You should see:
- `train.tsv`
- `dev.tsv`
- `test.tsv`
- `clips/` directory

**Expected time:** 30-60 minutes (depending on dataset size)

**Output:**
- `data_processed/train_stages.json`
- `data_processed/dev_stages.json`
- `data_processed/test_stages.json`
- `data_processed/*_stage_*.csv` files

---

#### Step 7: Curriculum Training
```bash
python main.py --step 7
```

**What it does:**
- **Step 5**: Creates dataset loaders (handled automatically)
- **Step 6**: Initializes Wav2Vec2.0-XLSR model
- **Step 7**: Trains model across 5 curriculum stages

**Training process:**
- Stage 1: Trains on easiest 20% of samples
- Stage 2: Trains on cumulative 40% (stage 1 + stage 2)
- Stage 3: Trains on cumulative 60% (stages 1-3)
- Stage 4: Trains on cumulative 80% (stages 1-4)
- Stage 5: Trains on all 100% of samples (stages 1-5)

**Expected time:** Several hours to days (depending on GPU and dataset size)

**Output:**
- `checkpoints/stage_1/best_model/`
- `checkpoints/stage_1/final_model/`
- `checkpoints/stage_1/metrics.json`
- Similar outputs for stages 2-5

**Monitoring:**
- Training loss is displayed in real-time
- Evaluation metrics (WER/CER) are calculated periodically
- Best model is saved automatically based on validation WER

---

#### Step 8: Evaluation
```bash
python main.py --step 8
```

**What it does:**
- Evaluates all training stages on test set
- Calculates WER (Word Error Rate) and CER (Character Error Rate)
- Saves predictions for analysis
- Generates evaluation results

**Expected time:** 30-60 minutes

**Output:**
- `checkpoints/evaluation_results.json`
- `checkpoints/stage_*/test_predictions.csv`

**Metrics:**
- **WER**: Word Error Rate (lower is better)
- **CER**: Character Error Rate (lower is better)

---

#### Step 10: Model Saving
```bash
python main.py --step 10 --create_inference
```

**What it does:**
- Saves the final trained model
- Exports processor and tokenizer
- Creates inference script for deployment

**Output:**
- `checkpoints/final_deployed_model/`
- `checkpoints/final_deployed_model/inference.py`
- `checkpoints/final_deployed_model/model_info.json`

---

#### Step 11: Analysis and Reporting
```bash
python main.py --step 11
```

**What it does:**
- Generates training curves
- Creates performance visualizations
- Produces summary reports
- Analyzes performance by difficulty level

**Expected time:** 5-10 minutes

**Output:**
- `analysis_results/training_curves.png`
- `analysis_results/evaluation_results.png`
- `analysis_results/difficulty_analysis.png`
- `analysis_results/summary_report.txt`

---

### Run Multiple Steps

```bash
# Run setup and data preparation
python main.py --step 0 --step 1-4

# Run training and evaluation
python main.py --step 7 --step 8
```

---

## Understanding the Steps

### Step 0: Environment Setup
- Verifies Python version
- Checks GPU availability
- Validates all dependencies
- Displays system configuration

### Steps 1-4: Data Preparation

**Step 1: Dataset Preparation**
- Loads TSV files (train.tsv, dev.tsv, test.tsv)
- Maps audio paths to transcripts
- Verifies audio files exist
- Filters invalid entries

**Step 2: Feature Extraction**
- Extracts audio duration using librosa
- Counts words in transcripts
- Calculates speech rate (words per second)
- Filters based on constraints (min/max duration, word count)

**Step 3: Difficulty Scoring**
- Normalizes features (duration, speech rate)
- Computes combined difficulty score
- Sorts samples by difficulty

**Step 4: Curriculum Data Splitting**
- Splits data into 5 stages based on difficulty percentiles
- Creates cumulative splits (each stage includes previous stages)
- Saves processed data as JSON and CSV

### Step 5: Dataset Loader
- PyTorch Dataset class for audio/text pairs
- Audio preprocessing (resampling, normalization)
- Text preprocessing (Bengali normalization)
- Batching and collation functions

### Step 6: Model Selection
- Loads Wav2Vec2.0-XLSR-53 pretrained model
- Initializes Wav2Vec2Processor
- Configures model for CTC loss
- Resizes token embeddings if needed

### Step 7: Curriculum Training
- Manual training loop with AdamW optimizer
- Linear warmup scheduler
- Gradient clipping
- Periodic evaluation and checkpointing
- Best model saving based on validation WER

### Step 8: Validation and Evaluation
- Evaluates on validation and test sets
- Calculates WER and CER using jiwer
- Saves predictions for analysis
- Performance analysis by difficulty

### Step 9: Text Preprocessing
- Bengali Unicode normalization
- Text filtering (min/max words)
- Integration with bnunicodenormalizer
- Applied automatically during data loading

### Step 10: Model Saving and Deployment
- Saves final model and processor
- Creates inference script
- Exports model metadata
- Ready for production deployment

### Step 11: Analysis and Reporting
- Training curves visualization
- Performance metrics plots
- Difficulty-based analysis
- Summary reports

---

## Output Structure

After running all steps, you'll have:

```
checkpoints/
├── stage_1/
│   ├── best_model/          # Best model based on validation WER
│   ├── final_model/         # Final model after training
│   └── metrics.json         # Training metrics
├── stage_2/
│   └── ...
├── stage_3/
│   └── ...
├── stage_4/
│   └── ...
├── stage_5/
│   └── ...
├── final_deployed_model/    # Final model for deployment
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   ├── vocab.json
│   ├── inference.py         # Inference script
│   └── model_info.json
├── evaluation_results.json  # Evaluation results for all stages
└── training_progress.json   # Training progress summary

data_processed/
├── train_stages.json        # Processed training data
├── dev_stages.json          # Processed dev data
├── test_stages.json         # Processed test data
├── train_stage_1.csv
├── train_stage_2.csv
├── ...
└── test_stage_1.csv

analysis_results/
├── training_curves.png      # Training loss and metrics
├── evaluation_results.png   # WER/CER by stage
├── difficulty_analysis.png  # Performance by difficulty
└── summary_report.txt       # Text summary
```

---

## Model Inference

After training, use the saved model for inference:

### Using the Inference Script

```bash
python checkpoints/final_deployed_model/inference.py \
    --model_path checkpoints/final_deployed_model \
    --audio_path path/to/audio.wav \
    --device cuda
```

### Using Python

```python
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import librosa
import soundfile as sf

# Load model and processor
model_path = "checkpoints/final_deployed_model"
processor = Wav2Vec2Processor.from_pretrained(model_path)
model = Wav2Vec2ForCTC.from_pretrained(model_path)
model.eval()

# Load and preprocess audio
audio, sr = sf.read("path/to/audio.wav")
audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

# Process audio
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")

# Inference
with torch.no_grad():
    logits = model(inputs.input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]

print(f"Transcription: {transcription}")
```

---

## Troubleshooting

### Out of Memory

**Problem**: CUDA out of memory error

**Solution**: Reduce batch size in `config.yaml`
```yaml
training:
  batch_size: 4  # Reduce from 8
  gradient_accumulation_steps: 8  # Increase to maintain effective batch size
```

### Slow Training

**Problem**: Training is very slow

**Solutions:**
1. Enable GPU (check with `python setup_environment.py`)
2. Reduce `num_workers` in config:
   ```yaml
   system:
     num_workers: 2  # Reduce from 4
   ```
3. Use gradient accumulation instead of larger batches
4. Check GPU utilization with `nvidia-smi`

### Audio Loading Errors

**Problem**: Errors loading audio files

**Solutions:**
1. Verify audio files exist:
   ```bash
   ls CommonVoice_Bengali_23_0/cv-corpus-23.0-2025-09-05/bn/clips/ | head
   ```
2. Check audio file formats (should be .mp3)
3. Install system audio libraries:
   - Linux: `sudo apt-get install libsndfile1`
   - macOS: `brew install libsndfile`

### Text Encoding Issues

**Problem**: Bengali text encoding errors

**Solutions:**
1. Ensure UTF-8 encoding for all text files
2. Update bnunicodenormalizer:
   ```bash
   pip install --upgrade bnunicodenormalizer
   ```
3. Check text preprocessing in `text_preprocessing.py`

### Model Download Issues

**Problem**: Cannot download model from HuggingFace

**Solutions:**
1. Check internet connection
2. Set up HuggingFace token if needed:
   ```bash
   huggingface-cli login
   ```
3. Use cache directory in config:
   ```yaml
   model:
     cache_dir: "./model_cache"
   ```

### Import Errors

**Problem**: Module not found errors

**Solutions:**
1. Verify virtual environment is activated
2. Reinstall requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Check Python version (should be 3.8+)

### Dataset Path Issues

**Problem**: Cannot find dataset files

**Solutions:**
1. Verify dataset is extracted
2. Check path in `config.yaml`:
   ```yaml
   dataset:
     root_dir: "CommonVoice_Bengali_23_0/cv-corpus-23.0-2025-09-05/bn"
   ```
3. Use absolute paths if relative paths don't work

---

## Technical Details

### Model Architecture
- **Base Model**: Wav2Vec2.0-XLSR-53 (Facebook)
- **Architecture**: Wav2Vec2ForCTC
- **Processor**: Wav2Vec2Processor
- **Tokenization**: Character-level CTC tokenizer

### Training Configuration
- **Optimizer**: AdamW
- **Scheduler**: Linear warmup with cosine decay
- **Loss Function**: CTC Loss
- **Mixed Precision**: FP16 (if GPU available)
- **Gradient Clipping**: Max norm 1.0

### Curriculum Learning Strategy
- **Stages**: 5 stages
- **Difficulty Metric**: Combined (duration + speech rate)
- **Cumulative Training**: Each stage includes all previous stages
- **Evaluation**: After each stage on validation set

### Evaluation Metrics
- **WER (Word Error Rate)**: Percentage of word-level errors
- **CER (Character Error Rate)**: Percentage of character-level errors
- **Lower is better** for both metrics

### Data Processing
- **Audio**: 16kHz sampling rate, mono, normalized
- **Text**: Bengali Unicode normalized, filtered by word count
- **Features**: Duration, word count, speech rate
- **Difficulty**: Normalized combined score

### Known Issues and Fixes

#### 1. Deprecated `as_target_processor()` Method
**Fixed**: Updated to use `processor.tokenizer()` directly

#### 2. Model Initialization with Vocab Size
**Fixed**: Added proper token embedding resizing

#### 3. Label Decoding
**Fixed**: Added proper handling for -100 padding tokens

#### 4. Error Handling
**Fixed**: Improved error messages and null checks

---

## Summary

This guide covers:
- ✅ Complete installation instructions
- ✅ Step-by-step execution guide
- ✅ Detailed explanation of each step
- ✅ Configuration options
- ✅ Troubleshooting guide
- ✅ Model inference examples
- ✅ Technical details

### Quick Reference

```bash
# Install and setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python setup_environment.py

# Run complete pipeline
python main.py --all

# Or run individual steps
python main.py --step 0        # Setup
python main.py --step 1-4      # Data preparation
python main.py --step 7        # Training
python main.py --step 8        # Evaluation
python main.py --step 10       # Save model
python main.py --step 11       # Analysis
```

### Expected Timeline
- **Setup**: 10-15 minutes
- **Data Preparation**: 30-60 minutes
- **Training**: Several hours to days (depending on hardware)
- **Evaluation**: 30-60 minutes
- **Analysis**: 5-10 minutes

### Support
For issues or questions:
1. Check this guide first
2. Review `config.yaml` for configuration
3. Check error messages for specific issues
4. Verify dataset and file paths

---

**Good luck with your Bengali ASR training! 🚀**

