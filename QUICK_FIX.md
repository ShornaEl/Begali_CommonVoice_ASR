# Quick Fix for Model Loading Error

## Problem
Getting `401 Unauthorized` or `Repository Not Found` errors when loading models.

## Solution: Login to HuggingFace

### Step 1: Get Your HuggingFace Token

1. Go to: https://huggingface.co/settings/tokens
2. Click "New token"
3. Give it a name (e.g., "BengaliASR")
4. Select "Read" access
5. Click "Generate token"
6. **Copy the token** (you won't see it again!)

### Step 2: Login

Run this command:
```bash
huggingface-cli login
```

When prompted, paste your token and press Enter.

### Step 3: Verify

Run the setup script:
```bash
python setup_huggingface.py
```

Or test directly:
```bash
python -c "from transformers import Wav2Vec2Processor; p = Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-base-960h'); print('Success!')"
```

### Step 4: Run Training

Now you can run training:
```bash
python main.py --step 7
```

## Alternative: Use Environment Variable

If you prefer not to use the CLI:

```bash
export HUGGING_FACE_HUB_TOKEN='your_token_here'
python main.py --step 7
```

## Still Having Issues?

1. Check your internet connection
2. Verify the token is correct
3. Make sure the token has "read" access
4. Try logging out and back in: `huggingface-cli logout` then `huggingface-cli login`

## Need Help?

Check `MODEL_SETUP.md` for more detailed troubleshooting.

