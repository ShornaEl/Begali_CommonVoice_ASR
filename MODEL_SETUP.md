# Model Setup Guide

## HuggingFace Authentication Error Fix

If you're getting a `401 Unauthorized` error when loading models, follow these steps:

### Option 1: Login to HuggingFace (Recommended)

```bash
# Install huggingface_hub if not already installed
pip install huggingface_hub

# Login to HuggingFace
huggingface-cli login

# Enter your HuggingFace token when prompted
# Get your token from: https://huggingface.co/settings/tokens
```

### Option 2: Use Local Model Files

If you've already downloaded the model:

1. Edit `config.yaml`:
```yaml
model:
  model_name: "facebook/wav2vec2-large-xlsr-53"
  local_files_only: true  # Set to true
  cache_dir: "./model_cache"
```

2. Make sure the model is in the cache directory

### Option 3: Download Model Manually

```bash
# Download the model manually
huggingface-cli download facebook/wav2vec2-large-xlsr-53 --local-dir ./model_cache/facebook/wav2vec2-large-xlsr-53

# Then set local_files_only: true in config.yaml
```

### Option 4: Use Alternative Models

If the default model doesn't work, try these alternatives in `config.yaml`:

```yaml
model:
  # Option 1: Base model (smaller, faster)
  model_name: "facebook/wav2vec2-base-960h"
  
  # Option 2: Large multilingual (recommended)
  model_name: "facebook/wav2vec2-large-xlsr-53"
  
  # Option 3: Bengali-specific (if available)
  model_name: "jonatasgrosman/wav2vec2-large-xlsr-53-bengali"
```

### Verify Setup

Test if the model loads correctly:

```bash
python -c "from transformers import Wav2Vec2Processor; p = Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-large-xlsr-53'); print('Model loaded successfully!')"
```

### Common Issues

1. **401 Unauthorized**: Login with `huggingface-cli login`
2. **404 Not Found**: Check model name is correct
3. **Network Error**: Check internet connection or use local files
4. **Token Expired**: Generate new token and login again

### Getting HuggingFace Token

1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access is enough)
3. Copy the token
4. Run `huggingface-cli login` and paste the token

