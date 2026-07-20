import os
import sys
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# Add the project root directory and src directory to the python path to allow importing src modules
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
src_path = os.path.join(project_root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from src.model import LuminaLM, Config
from src.tokenizer import CharTokenizer

# Initialize FastAPI App
app = FastAPI(title="Lumina-Scratch Backend API", description="Educational API for visual Transformer inner states")

# Enable CORS for browser UI access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and tokenizer
model: Optional[LuminaLM] = None
tokenizer: Optional[CharTokenizer] = None
device = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT_DIR = os.path.join(project_root, "checkpoints")
MODEL_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "lumina_model.pt")
TOKENIZER_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "lumina_tokenizer.json")

# --- DATA STRUCTURES ---
class TokenizeRequest(BaseModel):
    text: str

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 150
    temperature: float = 0.8
    top_k: int = 20

# Helper to generate beautiful, stable colors for tokens based on token ID
def get_token_color(token_id: int, total_vocab: int) -> str:
    # Use golden ratio conjugate to distribute hues nicely
    hue = (token_id * 137.5) % 360
    # Harmonized pastel-neon style colors
    return f"hsla({hue:.1f}, 85%, 70%, 0.2)"

def load_tokenizer_only() -> bool:
    global tokenizer
    try:
        if os.path.exists(TOKENIZER_CHECKPOINT):
            tokenizer = CharTokenizer()
            tokenizer.load(TOKENIZER_CHECKPOINT)
            return True
        return False
    except Exception as e:
        print(f"[Error Loading Tokenizer] {str(e)}")
        return False

def load_model_only() -> bool:
    global model
    try:
        if os.path.exists(MODEL_CHECKPOINT):
            # weights_only=False is required in PyTorch 2.6+ to load custom model.Config classes safely from local checkpoints
            checkpoint = torch.load(MODEL_CHECKPOINT, map_location=device, weights_only=False)
            config = checkpoint['config']
            
            model = LuminaLM(config)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            model.eval()
            return True
        return False
    except Exception as e:
        print(f"[Error Loading Model] {str(e)}")
        return False

# Load on startup
tokenizer_loaded = load_tokenizer_only()
model_loaded = load_model_only()

@app.get("/status")
def get_status():
    global model, tokenizer, model_loaded, tokenizer_loaded
    if not tokenizer_loaded:
        tokenizer_loaded = load_tokenizer_only()
    if not model_loaded:
        model_loaded = load_model_only()
        
    if model_loaded and model and tokenizer_loaded and tokenizer:
        return {
            "status": "ready",
            "model_type": "Decoder-only Transformer",
            "parameters": model.get_num_params(),
            "layers": model.config.n_layer,
            "heads": model.config.n_head,
            "embed_dim": model.config.n_embd,
            "block_size": model.config.block_size,
            "vocab_size": tokenizer.vocab_size,
            "device": device
        }
    else:
        tokenizer_status = "loaded" if tokenizer_loaded else "missing"
        return {
            "status": "not_trained",
            "tokenizer_status": tokenizer_status,
            "message": "Model checkpoints are training or loading. Please wait a moment..."
        }

@app.post("/tokenize")
def tokenize_text(request: TokenizeRequest):
    global tokenizer, tokenizer_loaded
    if not tokenizer_loaded:
        tokenizer_loaded = load_tokenizer_only()
        
    if not tokenizer_loaded or not tokenizer:
        raise HTTPException(status_code=400, detail="Tokenizer vocabulary not found yet.")
        
    encoded_ids = tokenizer.encode(request.text)
    
    tokens_info = []
    for i, token_id in enumerate(encoded_ids):
        # Translate token ID back to character representation
        char_rep = tokenizer.itos.get(token_id, "<?>")
        
        # Friendly labeling of whitespace/newlines
        friendly_rep = char_rep
        if char_rep == " ":
            friendly_rep = "␣"
        elif char_rep == "\n":
            friendly_rep = "↵"
            
        tokens_info.append({
            "index": i,
            "char": friendly_rep,
            "id": token_id,
            "color": get_token_color(token_id, tokenizer.vocab_size)
        })
        
    return {
        "text": request.text,
        "tokens": tokens_info,
        "token_ids": encoded_ids
    }

@app.post("/generate")
def generate_text(request: GenerateRequest):
    global model, tokenizer, model_loaded
    if not model_loaded or not model or not tokenizer:
        raise HTTPException(status_code=400, detail="Model and Tokenizer are not trained or loaded yet.")
        
    prompt = request.prompt
    if not prompt:
        prompt = "\n"
        
    encoded = tokenizer.encode(prompt)
    context = torch.tensor([encoded], dtype=torch.long, device=device)
    
    # Store history of generated token IDs
    generated_ids = list(encoded)
    
    # Run the generator
    block_size = model.config.block_size
    temp = request.temperature
    top_k = request.top_k
    
    with torch.no_grad():
        for _ in range(request.max_tokens):
            # Crop to fit inside attention window
            idx_cond = context[:, -block_size:]
            
            # Forward pass
            logits, _, _ = model(idx_cond)
            
            # Pick last step logits, apply temperature and top_k
            logits = logits[:, -1, :] / max(temp, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[..., [-1]]] = -float('inf')
                
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to context
            context = torch.cat((context, next_token), dim=1)
            generated_ids.append(next_token.item())
            
            # If hit special EOS token, stop
            if next_token.item() == tokenizer.stoi[tokenizer.eos_token]:
                break
                
    # Now that we have the full generated context, we run it through the model one more time
    # with return_attention=True to capture the final attention weights for the entire sequence!
    final_context = context
    _, _, attention_maps = model(final_context, return_attention=True)
    
    # Process attention maps
    # attention_maps: List of n_layers tensors of shape (1, n_heads, seq_len, seq_len)
    # We want to format this list for JSON consumption
    # We serialize this down to a list of lists of lists of lists: [Layer][Head][Query_Index][Key_Index]
    serialized_attention = []
    
    seq_len = final_context.size(1)
    
    for layer_idx, attn_tensor in enumerate(attention_maps):
        # shape: (1, n_head, seq_len, seq_len)
        # Convert to numpy/list
        layer_attn = attn_tensor[0].cpu().tolist() # shape (n_head, seq_len, seq_len)
        serialized_attention.append(layer_attn)
        
    # Map generated tokens to info structure
    tokens_info = []
    for i, token_id in enumerate(generated_ids):
        char_rep = tokenizer.itos.get(token_id, "<?>")
        friendly_rep = char_rep
        if char_rep == " ":
            friendly_rep = "␣"
        elif char_rep == "\n":
            friendly_rep = "↵"
            
        tokens_info.append({
            "index": i,
            "char": friendly_rep,
            "id": token_id,
            "color": get_token_color(token_id, tokenizer.vocab_size)
        })
        
    return {
        "prompt": prompt,
        "tokens": tokens_info,
        "attention": serialized_attention, # Shape: (Layers, Heads, Seq_len, Seq_len)
        "num_layers": len(serialized_attention),
        "num_heads": len(serialized_attention[0]) if serialized_attention else 0
    }

if __name__ == "__main__":
    import uvicorn
    print("[Backend] Starting development server...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
