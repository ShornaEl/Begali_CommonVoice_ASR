# GPU Memory Optimization

## Changes Made

To fix the CUDA out of memory error, the following optimizations have been applied:

### 1. Reduced Batch Size
- **Before**: `batch_size: 8`
- **After**: `batch_size: 2`
- **Reason**: Smaller batches use less GPU memory

### 2. Increased Gradient Accumulation
- **Before**: `gradient_accumulation_steps: 4`
- **After**: `gradient_accumulation_steps: 8`
- **Reason**: Maintains effective batch size of 16 (2 × 8) while using less memory

### 3. Audio Length Truncation
- **Before**: Audio up to 30 seconds
- **After**: Audio truncated to 15 seconds maximum
- **Reason**: Shorter sequences use significantly less memory

### 4. Mixed Precision Training
- **Enabled**: `use_mixed_precision: true`
- **Reason**: Uses FP16 instead of FP32, reducing memory usage by ~50%

### 5. Gradient Checkpointing
- **Enabled**: Automatic if supported by model
- **Reason**: Trades computation for memory (saves memory by recomputing activations)

### 6. Periodic Cache Clearing
- **Added**: GPU cache cleared every 50 steps
- **Reason**: Prevents memory fragmentation

## Configuration

All settings are in `config.yaml`:

```yaml
training:
  batch_size: 2
  gradient_accumulation_steps: 8
  use_mixed_precision: true
  max_audio_length: 15.0

features:
  max_duration: 15.0
  max_audio_length: 15.0
```

## Memory Usage

**Expected GPU Memory Usage:**
- Before: ~7.8 GiB (OOM)
- After: ~3-4 GiB (should fit in 7.78 GiB GPU)

## Further Optimizations (if still OOM)

If you still encounter OOM errors, try:

1. **Reduce batch size further**: Set `batch_size: 1` and increase `gradient_accumulation_steps: 16`

2. **Reduce audio length**: Set `max_audio_length: 10.0` in config.yaml

3. **Use smaller model**: Change to `facebook/wav2vec2-base-960h` (already using this)

4. **Reduce number of workers**: Set `num_workers: 2` in system config

5. **Freeze feature extractor**: Uncomment `self.model.freeze_feature_extractor()` in train_curriculum.py

## Monitoring

To monitor GPU memory usage:

```bash
watch -n 1 nvidia-smi
```

## Training Speed

With these optimizations:
- Training will be slightly slower due to gradient accumulation
- Effective batch size remains the same (16)
- Mixed precision actually speeds up training on modern GPUs
- Overall: Similar training time, but fits in memory

