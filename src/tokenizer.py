import json
import os
from typing import List, Dict, Union

class CharTokenizer:
    """
    A simple from-scratch character-level tokenizer.
    It builds a vocabulary of unique characters from the input text,
    assigns each character a unique integer ID, and handles encoding/decoding.
    """
    def __init__(self):
        self.stoi: Dict[str, int] = {}  # String to Index mapping
        self.itos: Dict[int, str] = {}  # Index to String mapping
        self.vocab_size: int = 0
        
        # Define special tokens
        self.pad_token = "<|pad|>"
        self.unk_token = "<|unk|>"
        self.eos_token = "<|endoftext|>"
        
        self.special_tokens = [self.pad_token, self.unk_token, self.eos_token]

    def build_vocab(self, text: str) -> None:
        """
        Builds the character vocabulary from a raw text corpus.
        """
        # Find all unique characters in the text
        unique_chars = sorted(list(set(text)))
        
        # Initialize mappings starting with special tokens
        self.stoi = {token: i for i, token in enumerate(self.special_tokens)}
        
        # Add the unique characters
        for char in unique_chars:
            if char not in self.stoi:
                self.stoi[char] = len(self.stoi)
                
        # Create inverse mapping
        self.itos = {i: char for char, i in self.stoi.items()}
        self.vocab_size = len(self.stoi)
        print(f"[Tokenizer] Vocabulary built with {self.vocab_size} unique characters (including {len(self.special_tokens)} special tokens).")

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """
        Encodes a string of text into a list of integer token IDs.
        """
        ids = []
        for char in text:
            if char in self.stoi:
                ids.append(self.stoi[char])
            else:
                # Handle unknown characters
                ids.append(self.stoi[self.unk_token])
        
        if add_eos:
            ids.append(self.stoi[self.eos_token])
            
        return ids

    def decode(self, ids: List[int]) -> str:
        """
        Decodes a list of integer token IDs back into a string of text.
        """
        chars = []
        for token_id in ids:
            if token_id in self.itos:
                char = self.itos[token_id]
                # Filter out special tokens during rendering
                if char not in self.special_tokens:
                    chars.append(char)
                elif char == self.eos_token:
                    chars.append("\n") # Map EOS to newline for readability in CLI/visualizer
            else:
                chars.append("?")
        return "".join(chars)

    def save(self, filepath: str) -> None:
        """
        Saves the tokenizer vocabulary to a JSON file.
        """
        data = {
            "stoi": self.stoi,
            "itos": {str(k): v for k, v in self.itos.items()},
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens
        }
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"[Tokenizer] Vocabulary saved to {filepath}")

    def load(self, filepath: str) -> None:
        """
        Loads the tokenizer vocabulary from a JSON file.
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.stoi = data["stoi"]
        self.itos = {int(k): v for k, v in data["itos"].items()}
        self.vocab_size = data["vocab_size"]
        self.special_tokens = data["special_tokens"]
        print(f"[Tokenizer] Vocabulary loaded from {filepath}. Vocab size: {self.vocab_size}")

if __name__ == "__main__":
    # Quick self-test
    sample_text = "Hello, World! Welcome to LLMs from scratch."
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(sample_text)
    
    encoded = tokenizer.encode("Hello World!")
    print("Encoded IDs:", encoded)
    
    decoded = tokenizer.decode(encoded)
    print("Decoded String:", decoded)
    
    # Verify lossless round-trip
    assert decoded == "Hello World!", "Round-trip failed!"
    print("Success: Round-trip is lossless!")
