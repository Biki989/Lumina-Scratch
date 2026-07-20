import os
import urllib.request
import torch
import time
from model import LuminaLM, Config
from tokenizer import CharTokenizer

# --- CONFIGURATION & HYPERPARAMETERS ---
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "input.txt")
CHECKPOINT_DIR = "checkpoints"
MODEL_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "lumina_model.pt")
TOKENIZER_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "lumina_tokenizer.json")

# Hyperparameters (tuned to run quickly and nicely on CPU and GPUs)
BATCH_SIZE = 64            # Number of independent sequences to process in parallel
BLOCK_SIZE = 128           # Maximum context length for predictions (reduced for fast CPU training)
MAX_ITERS = 2000           # How many training iterations to run
EVAL_INTERVAL = 200        # How often to evaluate training & validation loss
LEARNING_RATE = 1e-3       # AdamW learning rate
EVAL_ITERS = 50            # How many batches to average for loss evaluation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model Architecture Configuration (Very small, lightweight for immediate training)
N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.1

def download_dataset():
    """Downloads the Tiny Shakespeare training dataset if not present locally."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    if not os.path.exists(DATA_PATH):
        print(f"[Dataset] Downloading Tiny Shakespeare from {DATA_URL}...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print(f"[Dataset] Saved to {DATA_PATH}")
    else:
        print("[Dataset] Local dataset found.")

def load_data_and_tokenizer():
    """Reads dataset, initializes and trains tokenizer, and tokenizes corpus."""
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        text = f.read()
        
    print(f"[Dataset] Total characters in Shakespeare corpus: {len(text):,}")
    
    # Initialize and build character tokenizer
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(text)
    
    # Save vocabulary for inference / web visualizer
    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)
    tokenizer.save(TOKENIZER_CHECKPOINT)
    
    # Encode complete text into tokens
    print("[Dataset] Tokenizing complete text corpus...")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    
    # Split into train/validation sets (90% training, 10% validation)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    return train_data, val_data, tokenizer

def get_batch(data: torch.Tensor, batch_size: int, block_size: int):
    """
    Generates a small batch of inputs X and targets Y.
    Targets Y are shifted 1 step forward compared to X.
    """
    # Sample random starting indices in the dataset
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # Pack sequences into batch matrices
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    
    # Move tensor data to CUDA/CPU device
    x, y = x.to(DEVICE), y.to(DEVICE)
    return x, y

@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size):
    """Averages losses over multiple batches for smoother tracking."""
    out = {}
    model.eval() # Set model to evaluation mode (e.g. disables dropout)
    
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data, batch_size, block_size)
            _, loss, _ = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
        
    model.train() # Set back to training mode
    return out

def generate_sample(model, tokenizer, max_new_tokens=100):
    """Generates a snippet of text to showcase model learning stage."""
    model.eval()
    # Start with a newline character token as context
    context = torch.tensor([[tokenizer.stoi['\n']]], dtype=torch.long, device=DEVICE)
    
    # Standard text generation loop
    generated = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop context if it exceeds model block size
            idx_cond = context[:, -BLOCK_SIZE:]
            logits, _, _ = model(idx_cond)
            # Focus only on logits of the last token
            logits = logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            # Sample next token from probability distribution
            next_token = torch.multinomial(probs, num_samples=1)
            context = torch.cat((context, next_token), dim=1)
            generated.append(next_token.item())
            
    model.train()
    return tokenizer.decode(generated)

def main():
    print(f"=== Starting Lumina-Scratch Training on Device: {DEVICE} ===")
    
    # 1. Download & Process data
    download_dataset()
    train_data, val_data, tokenizer = load_data_and_tokenizer()
    
    # 2. Instantiate custom Transformer model
    config = Config(
        vocab_size=tokenizer.vocab_size,
        block_size=BLOCK_SIZE,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD,
        dropout=DROPOUT
    )
    
    model = LuminaLM(config).to(DEVICE)
    
    # 3. Create optimizer (AdamW is standard for modern LLMs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # 4. Training loop
    best_val_loss = float('inf')
    start_time = time.time()
    
    print("\n--- Training Progress ---")
    for step in range(MAX_ITERS + 1):
        
        # Periodically evaluate loss and show model's text generation output
        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, train_data, val_data, BATCH_SIZE, BLOCK_SIZE)
            elapsed = time.time() - start_time
            print(f"Step {step:4d}/{MAX_ITERS} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Elapsed: {elapsed:.1f}s")
            
            # Save checkpoint if it's the best validation loss so far
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'config': config,
                    'vocab_size': tokenizer.vocab_size
                }, MODEL_CHECKPOINT)
                print(f"  --> Saved new best model checkpoint to {MODEL_CHECKPOINT}")
            
            # Print text completion sample
            sample_text = generate_sample(model, tokenizer, max_new_tokens=120)
            print("-" * 50)
            print(f"Sample generation at step {step}:")
            print(sample_text)
            print("-" * 50 + "\n")
            
        # Draw training batch
        xb, yb = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE)
        
        # Forward pass & loss computation
        logits, loss, _ = model(xb, yb)
        
        # Backward pass & parameter optimization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        
    print(f"Training completed in {time.time() - start_time:.1f} seconds!")
    print(f"Best Validation Loss achieved: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
