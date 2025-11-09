#!/usr/bin/env python3
"""
Helper script to setup HuggingFace authentication
"""

import subprocess
import sys
import os

def check_huggingface_login():
    """Check if user is logged into HuggingFace"""
    try:
        from huggingface_hub import whoami
        user = whoami()
        print(f"✓ Already logged in as: {user['name']}")
        return True
    except Exception:
        print("✗ Not logged into HuggingFace")
        return False

def login_huggingface():
    """Guide user through HuggingFace login"""
    print("="*60)
    print("HuggingFace Authentication Setup")
    print("="*60)
    print("\nTo use the models, you need to login to HuggingFace.")
    print("\nSteps:")
    print("1. Get your HuggingFace token from:")
    print("   https://huggingface.co/settings/tokens")
    print("\n2. Create a new token with 'read' access")
    print("\n3. Run this command:")
    print("   huggingface-cli login")
    print("\n4. Paste your token when prompted")
    print("\nAlternatively, you can set the token as an environment variable:")
    print("   export HUGGING_FACE_HUB_TOKEN='your_token_here'")
    print("\n" + "="*60)
    
    # Try to run the login command
    response = input("\nDo you want to login now? (y/n): ")
    if response.lower() == 'y':
        try:
            subprocess.run([sys.executable, "-m", "huggingface_hub.cli.login"], check=True)
            print("\n✓ Login successful!")
            return True
        except subprocess.CalledProcessError:
            print("\n✗ Login failed. Please run 'huggingface-cli login' manually.")
            return False
        except FileNotFoundError:
            print("\n✗ huggingface_hub not installed. Installing...")
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)
            subprocess.run([sys.executable, "-m", "huggingface_hub.cli.login"], check=True)
            return True
    return False

def test_model_loading():
    """Test if we can load a model"""
    print("\nTesting model loading...")
    try:
        from transformers import Wav2Vec2Processor
        # Try a simple model first
        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
        print("✓ Model loading works!")
        return True
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

def main():
    """Main function"""
    print("\n" + "="*60)
    print("HuggingFace Model Setup")
    print("="*60 + "\n")
    
    # Check if already logged in
    if check_huggingface_login():
        if test_model_loading():
            print("\n✓ Everything is set up correctly!")
            return
    
    # Try to login
    if login_huggingface():
        if test_model_loading():
            print("\n✓ Setup complete! You can now run training.")
        else:
            print("\n⚠ Login successful but model loading still fails.")
            print("This might be a network issue or the model name is incorrect.")
    else:
        print("\n⚠ Please login manually using: huggingface-cli login")
        print("Then run this script again to verify.")

if __name__ == "__main__":
    main()

