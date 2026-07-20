import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

@dataclass
class Config:
    """Hyperparameters for the Lumina-Scratch LLM."""
    vocab_size: int = 100       # Size of vocabulary (e.g. unique characters)
    block_size: int = 256       # Maximum context length (sequence length)
    n_layer: int = 4            # Number of Transformer blocks
    n_head: int = 4             # Number of attention heads
    n_embd: int = 128           # Embedding dimension size
    dropout: float = 0.1        # Dropout rate for regularizing the model
    bias: bool = True           # Whether to use bias in linear layers (like GPT-2)

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention layer with support for returning 
    attention weight matrices for visual analysis.
    """
    def __init__(self, config: Config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "Embedding dimension must be divisible by number of heads"
        
        # Key, Query, Value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        # Regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        
        # Causal mask to ensure attention is only paid to the past.
        # Registers it as a buffer so it moves with the module but isn't a learnable parameter.
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, C = x.size() # Batch size, sequence length, embedding dimension (n_embd)
        
        # Calculate query, key, values for all heads in batch and move head dimension to be batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        
        # Reshape to (Batch, Head, Seq_Len, Head_Dim)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # Causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # Apply the causal mask so that tokens cannot attend to future tokens
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        
        # Compute probabilities
        att_weights = F.softmax(att, dim=-1)
        att_prob = self.attn_dropout(att_weights)
        
        # Multiply attention weights by value vectors
        y = att_prob @ v # (B, nh, T, hs)
        
        # Re-assemble all head outputs side-by-side
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        
        # Return attention weights if requested (detached to prevent tracking gradients)
        saved_attn = att_weights.detach() if return_attention else None
        
        return y, saved_attn

class FeedForward(nn.Module):
    """A standard Multi-Layer Perceptron (MLP) block for the Transformer."""
    def __init__(self, config: Config):
        super().__init__()
        # Standard GPT configuration expands dimension by 4x
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    """
    A single Transformer Decoder Block. 
    Uses pre-layer normalization (Pre-LN) for more stable training.
    """
    def __init__(self, config: Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Self-attention with pre-normalization and residual connection
        attn_out, attn_weights = self.attn(self.ln_1(x), return_attention=return_attention)
        x = x + attn_out
        
        # Feedforward MLP with pre-normalization and residual connection
        x = x + self.mlp(self.ln_2(x))
        
        return x, attn_weights

class LuminaLM(nn.Module):
    """
    The complete Decoder-Only Autoregressive Transformer Language Model.
    """
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd), # Token embeddings
            wpe = nn.Embedding(config.block_size, config.n_embd), # Absolute positional embeddings
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]), # Stack of blocks
            ln_f = nn.LayerNorm(config.n_embd), # Final Layer Normalization
        ))
        
        # Language modeling head maps hidden states to output vocabulary logits
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Tie the weights of the embedding layer and the language model head (weight sharing/tying)
        # This is standard practice, saves parameters, and improves generalization
        self.transformer.wte.weight = self.lm_head.weight
        
        # Initialize all weights professionally
        self.apply(self._init_weights)
        print(f"[Model] LuminaLM initialized with {self.get_num_params():,} parameters.")

    def get_num_params(self) -> int:
        """Calculate total number of parameters in the model."""
        n_params = sum(p.numel() for p in self.parameters())
        # Deduct weight tied parameters (wte and lm_head share weights)
        n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        """Initializes model parameters standard for LLMs."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[torch.Tensor]]]:
        device = idx.device
        b, t = idx.size()
        
        # Enforce that sequence lengths don't exceed model capability
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is {self.config.block_size}"
        
        # Compute absolute position indices: [0, 1, ..., t-1]
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # shape (1, t)
        
        # Embed tokens and positions, then combine
        tok_emb = self.transformer.wte(idx) # (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # (1, t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        
        # Pass hidden states through all stacked Transformer Blocks
        attention_maps = []
        for block in self.transformer.h:
            x, attn_weights = block(x, return_attention=return_attention)
            if return_attention:
                attention_maps.append(attn_weights)
                
        # Final layer normalization
        x = self.transformer.ln_f(x)
        
        # Project hidden states to token vocabulary logits
        logits = self.lm_head(x) # (b, t, vocab_size)
        
        # If training targets are provided, compute Cross-Entropy Loss
        loss = None
        if targets is not None:
            # Flatten outputs and targets for F.cross_entropy
            # logits: (B * T, vocab_size), targets: (B * T)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            
        return logits, loss, attention_maps if return_attention else None

if __name__ == "__main__":
    # Self-test code
    config = Config(vocab_size=65, block_size=128, n_layer=2, n_head=2, n_embd=64)
    model = LuminaLM(config)
    
    # Create dummy input batch (Batch size = 2, Sequence length = 10)
    x = torch.randint(0, 65, (2, 10))
    targets = torch.randint(0, 65, (2, 10))
    
    # Run standard forward pass with loss
    logits, loss, _ = model(x, targets)
    print("Logits Shape:", logits.shape)
    print("Loss value:", loss.item() if loss is not None else "None")
    
    # Test generation-mode with attention extraction
    logits, _, attns = model(x, return_attention=True)
    print("Extracted Attention Maps count:", len(attns))
    print("First Layer Attention Shape:", attns[0].shape) # Should be (B, n_head, T, T) -> (2, 2, 10, 10)
    assert attns[0].shape == (2, config.n_head, 10, 10)
    print("All internal model structures verified successfully!")
