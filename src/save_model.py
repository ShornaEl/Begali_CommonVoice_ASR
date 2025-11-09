#!/usr/bin/env python3
"""
Step 10: Model Saving and Deployment
Save the final fine-tuned model and processor.
Export the model for inference or serving.
Optionally upload it to a model hub or internal repository.
"""

import argparse
import shutil
from pathlib import Path
import yaml
import json
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torch

def save_final_model(config_path="config.yaml", stage_num=None, output_path=None):
    """Save the final model and processor"""
    # If config_path is relative, look for it in the project root
    config_file = Path(config_path)
    if not config_file.is_absolute():
        # Look in parent directory (project root)
        project_root = Path(__file__).parent.parent
        config_file = project_root / config_path
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    training_config = config['training']
    model_dir = Path(training_config['output_dir'])
    
    # Determine which model to save
    if stage_num:
        model_path = model_dir / f"stage_{stage_num}" / "final_model"
    else:
        # Use the final stage model
        num_stages = config['curriculum']['num_stages']
        model_path = model_dir / f"stage_{num_stages}" / "final_model"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return False
    
    # Determine output path
    if output_path is None:
        output_path = model_dir / "final_deployed_model"
    else:
        output_path = Path(output_path)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model from: {model_path}")
    print(f"Saving to: {output_path}")
    
    # Load and save model
    try:
        model = Wav2Vec2ForCTC.from_pretrained(str(model_path))
        processor = Wav2Vec2Processor.from_pretrained(str(model_path))
        
        # Save model and processor
        model.save_pretrained(str(output_path))
        processor.save_pretrained(str(output_path))
        
        # Save model info
        model_info = {
            'model_name': config['model']['model_name'],
            'base_model': config['model']['model_name'],
            'training_stage': stage_num if stage_num else config['curriculum']['num_stages'],
            'num_stages': config['curriculum']['num_stages'],
            'target_sampling_rate': config['features']['target_sampling_rate'],
            'vocab_size': len(processor.tokenizer),
            'model_path': str(output_path)
        }
        
        info_file = output_path / "model_info.json"
        with open(info_file, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"\n✓ Model saved successfully to: {output_path}")
        print(f"✓ Model info saved to: {info_file}")
        
        # Print model summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\nModel Summary:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Vocabulary size: {model_info['vocab_size']}")
        
        return True
        
    except Exception as e:
        print(f"Error saving model: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_inference_script(output_path):
    """Create a simple inference script for the saved model"""
    inference_script = """#!/usr/bin/env python3
\"\"\"
Inference script for Bengali ASR model
\"\"\"

import torch
import librosa
import soundfile as sf
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from pathlib import Path
import argparse

def load_model(model_path):
    \"\"\"Load model and processor\"\"\"
    processor = Wav2Vec2Processor.from_pretrained(model_path)
    model = Wav2Vec2ForCTC.from_pretrained(model_path)
    return model, processor

def transcribe_audio(audio_path, model, processor, device='cpu'):
    \"\"\"Transcribe audio file\"\"\"
    # Load audio
    audio, sampling_rate = sf.read(audio_path)
    
    # Resample to 16kHz if needed
    target_sr = 16000
    if sampling_rate != target_sr:
        audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sr)
    
    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    
    # Normalize
    audio = audio.astype(np.float32)
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    
    # Process
    inputs = processor(audio, sampling_rate=target_sr, return_tensors="pt")
    
    # Move to device
    if device != 'cpu':
        inputs = {k: v.to(device) for k, v in inputs.items()}
        model = model.to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(inputs.input_values).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = processor.batch_decode(predicted_ids)[0]
    
    return transcription

def main():
    parser = argparse.ArgumentParser(description="Bengali ASR Inference")
    parser.add_argument("--model_path", required=True, help="Path to saved model")
    parser.add_argument("--audio_path", required=True, help="Path to audio file")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model, processor = load_model(args.model_path)
    
    # Transcribe
    print(f"Transcribing {args.audio_path}...")
    transcription = transcribe_audio(args.audio_path, model, processor, args.device)
    
    print(f"\\nTranscription: {transcription}")

if __name__ == "__main__":
    import numpy as np
    main()
"""
    
    script_path = Path(output_path) / "inference.py"
    with open(script_path, 'w') as f:
        f.write(inference_script)
    
    # Make executable
    script_path.chmod(0o755)
    
    print(f"✓ Inference script created at: {script_path}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Save final model for deployment")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--stage", type=int, help="Specific stage to save (default: final stage)")
    parser.add_argument("--output", help="Output path for saved model")
    parser.add_argument("--create_inference", action="store_true", help="Create inference script")
    
    args = parser.parse_args()
    
    # Save model
    success = save_final_model(args.config, args.stage, args.output)
    
    if success and args.create_inference:
        if args.output:
            output_path = Path(args.output)
        else:
            # If config_path is relative, look for it in the project root
            config_file = Path(args.config)
            if not config_file.is_absolute():
                project_root = Path(__file__).parent.parent
                config_file = project_root / args.config
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            project_root = Path(__file__).parent.parent
            output_path = project_root / Path(config['training']['output_dir']) / "final_deployed_model"
        create_inference_script(output_path)
    
    return success

if __name__ == "__main__":
    main()

