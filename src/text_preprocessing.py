#!/usr/bin/env python3
"""
Step 9: Text Preprocessing and Normalization for Bengali ASR
"""

import re
import unicodedata
from bnunicodenormalizer import Normalizer

class BengaliTextPreprocessor:
    """Text preprocessing for Bengali ASR"""
    
    def __init__(self, config=None):
        """Initialize Bengali text preprocessor"""
        self.normalizer = Normalizer()
        self.config = config or {}
        
    def normalize_unicode(self, text):
        """Normalize Unicode characters"""
        if not self.config.get('normalize_unicode', True):
            return text
        # Normalize to NFC (Canonical Composition)
        return unicodedata.normalize('NFC', text)
    
    def normalize_bengali(self, text):
        """Normalize Bengali text using bnunicodenormalizer
        
        Note: bnunicodenormalizer works on single words, so we normalize word by word
        """
        try:
            # bnunicodenormalizer Normalizer is callable and works on single words
            # Split text into words, normalize each word, then join
            words = text.split()
            normalized_words = []
            
            for word in words:
                try:
                    # Normalize each word
                    result = self.normalizer(word)
                    if result and isinstance(result, dict):
                        normalized_word = result.get('normalized', word)
                        if normalized_word:
                            normalized_words.append(normalized_word)
                        else:
                            normalized_words.append(word)
                    elif result and isinstance(result, str):
                        normalized_words.append(result)
                    else:
                        normalized_words.append(word)
                except Exception:
                    # If normalization fails for a word, keep the original word
                    normalized_words.append(word)
            
            # Join normalized words back together
            return ' '.join(normalized_words)
            
        except Exception as e:
            # If entire normalization fails, return original text
            # Only print warning for first few failures to avoid spam
            if not hasattr(self, '_normalization_warning_count'):
                self._normalization_warning_count = 0
            if self._normalization_warning_count < 5:
                print(f"Warning: Normalization failed for text: {text[:50]}... Error: {e}")
                self._normalization_warning_count += 1
            return text
    
    def remove_punctuation(self, text):
        """Remove punctuation if configured"""
        if self.config.get('remove_punctuation', False):
            # Remove common punctuation but keep Bengali punctuation marks that might be useful
            # Keep: period, comma, question mark, exclamation (Bengali versions)
            # Remove: quotes, brackets, etc.
            text = re.sub(r'[^\w\s\u0964\u0965\u09F7\u09F8]', '', text)
        return text
    
    def lowercase(self, text):
        """Lowercase text if configured"""
        if self.config.get('lowercase', False):
            return text.lower()
        return text
    
    def normalize_text(self, text):
        """Complete text normalization pipeline"""
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Unicode normalization
        text = self.normalize_unicode(text)
        
        # Step 2: Bengali-specific normalization
        text = self.normalize_bengali(text)
        
        # Step 3: Remove punctuation (optional)
        text = self.remove_punctuation(text)
        
        # Step 4: Lowercase (optional, usually not done for Bengali)
        text = self.lowercase(text)
        
        # Step 5: Clean whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def filter_text(self, text, min_words=2, max_words=50):
        """Filter text based on word count"""
        if not text:
            return None
        
        words = text.split()
        word_count = len(words)
        
        if word_count < min_words or word_count > max_words:
            return None
        
        return text
    
    def process_sentence(self, sentence):
        """Process a single sentence through the full pipeline"""
        if not sentence:
            return None
        
        # Normalize
        normalized = self.normalize_text(sentence)
        
        # Filter
        filtered = self.filter_text(
            normalized,
            min_words=self.config.get('min_words', 2),
            max_words=self.config.get('max_words', 50)
        )
        
        return filtered
    
    def process_batch(self, sentences):
        """Process a batch of sentences"""
        processed = []
        for sentence in sentences:
            processed_sent = self.process_sentence(sentence)
            if processed_sent:
                processed.append(processed_sent)
        return processed

def test_preprocessing():
    """Test the preprocessing functions"""
    config = {
        'normalize_unicode': True,
        'remove_punctuation': False,
        'lowercase': False,
        'min_words': 2,
        'max_words': 50
    }
    
    preprocessor = BengaliTextPreprocessor(config)
    
    test_sentences = [
        "বাংলাদেশ একটি সুন্দর দেশ।",
        "তিনি   একটি    বই   পড়ছেন।",  # Multiple spaces
        "Hello World",  # English (should be filtered or handled)
        "তিনি",  # Too short
    ]
    
    print("Testing Bengali Text Preprocessing:")
    print("=" * 60)
    for sent in test_sentences:
        processed = preprocessor.process_sentence(sent)
        print(f"Original: {sent}")
        print(f"Processed: {processed}")
        print("-" * 60)

if __name__ == "__main__":
    test_preprocessing()

