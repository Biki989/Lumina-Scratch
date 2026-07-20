import os
import sys
import torch
import time
from model import LuminaLM, Config
from tokenizer import CharTokenizer

CHECKPOINT_DIR = "checkpoints"
MODEL_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "lumina_model.pt")
TOKENIZER_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "lumina_tokenizer.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_system():
    """Loads tokenizer and PyTorch model from checkpoints."""
    if not os.path.exists(MODEL_CHECKPOINT) or not os.path.exists(TOKENIZER_CHECKPOINT):
        print("[Error] Trained model or tokenizer not found in 'checkpoints/' folder.")
        print("Please run 'python src/train.py' first to train and save the model.")
        sys.exit(1)
        
    # 1. Load tokenizer
    tokenizer = CharTokenizer()
    tokenizer.load(TOKENIZER_CHECKPOINT)
    
    # 2. Load model state and configuration
    checkpoint = torch.load(MODEL_CHECKPOINT, map_location=DEVICE, weights_only=False)
    config = checkpoint['config']
    
    model = LuminaLM(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval() # Put model in evaluation mode
    
    print(f"[System] Loaded trained model ({model.get_num_params():,} parameters) on {DEVICE}.\n")
    return model, tokenizer

def sample_next_token(logits, temperature=1.0, top_k=0):
    """
    Applies temperature scaling and top-k filtering to the final token logits.
    """
    # Scale logits by temperature
    logits = logits / max(temperature, 1e-5)
    
    # Optional Top-K filtering
    if top_k > 0:
        # Get values and indices of top k logits
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        # Zero out (mask) all logits below the threshold
        logits[logits < v[..., [-1]]] = -float('inf')
        
    probs = torch.softmax(logits, dim=-1)
    
    # Sample from the probability distribution
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token

def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_k=40):
    """
    Generates text starting with the prompt, outputting it character-by-character.
    """
    # Encode user prompt
    encoded_prompt = tokenizer.encode(prompt)
    if not encoded_prompt:
        encoded_prompt = [tokenizer.stoi['\n']]
        
    context = torch.tensor([encoded_prompt], dtype=torch.long, device=DEVICE)
    
    print("\n--- Generating Response ---")
    sys.stdout.write(prompt)
    sys.stdout.flush()
    
    # Track the block size of the model config to crop inputs
    block_size = model.config.block_size
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop context if it exceeds block size
            idx_cond = context[:, -block_size:]
            
            # Forward pass
            logits, _, _ = model(idx_cond)
            
            # Retrieve last token logits
            logits = logits[:, -1, :]
            
            # Sample next token
            next_token = sample_next_token(logits, temperature, top_k)
            
            # Append to context
            context = torch.cat((context, next_token), dim=1)
            
            # Stream the generated token character to screen
            char = tokenizer.decode([next_token.item()])
            sys.stdout.write(char)
            sys.stdout.flush()
            
            # Tiny sleep to make the stream effect pleasant
            time.sleep(0.015)
            
            # Stop generating if we hit the EOS special token
            if next_token.item() == tokenizer.stoi[tokenizer.eos_token]:
                break
                
    print("\n" + "-" * 30 + "\n")

def main():
    print("=== Lumina-Scratch CLI Interactive Inference ===")
    model, tokenizer = load_system()
    
    # Initial parameters
    temp = 0.8
    top_k = 10
    max_tokens = 250
    
    print(f"Sampling Parameters: Temperature={temp}, Top-K={top_k}, Max New Tokens={max_tokens}")
    print("Commands: '/temp <val>' to change temperature, '/topk <val>' to change top_k, '/exit' to exit.")
    
    while True:
        try:
            prompt = input("Enter prompt > ")
            if not prompt.strip():
                continue
                
            if prompt.strip() == "/exit":
                break
            elif prompt.strip().startswith("/temp "):
                try:
                    temp = float(prompt.split()[1])
                    print(f"Temperature updated to {temp}")
                except ValueError:
                    print("Invalid value for temperature.")
                continue
            elif prompt.strip().startswith("/topk "):
                try:
                    top_k = int(prompt.split()[1])
                    print(f"Top-K updated to {top_k}")
                except ValueError:
                    print("Invalid value for Top-K.")
                continue
                
            generate(model, tokenizer, prompt, max_new_tokens=max_tokens, temperature=temp, top_k=top_k)
            
        except KeyboardInterrupt:
            print("\nExiting CLI generation...")
            break

if __name__ == "__main__":
    main()
