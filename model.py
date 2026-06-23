import torch
import torch.nn as nn
from torch.nn import functional as F

class CausalAttentionHead(nn.Module):
    """
    Phase 3: A single attention head that calculates context 
    while using a causal mask to prevent looking into the future.
    """
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        # Linear projection layers for Queries, Keys, and Values
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        
        # Causal mask registry (lower-triangular matrix)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        
        # Emit vectors
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)
        v = self.value(x) # (B, T, head_size)
        
        # Calculate raw Attention Scores: (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        
        # Apply Causal Mask (Blindfold the future elements with negative infinity)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        
        # Convert raw scores to clean probability percentages
        wei = F.softmax(wei, dim=-1)
        
        # Apply percentages to the values: (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """
    Phase 3: Multiple attention heads running in parallel 
    to gather context from different perspectives.
    """
    def __init__(self, num_heads, head_size, n_embd, block_size):
        super().__init__()
        # Run independent heads simultaneously
        self.heads = nn.ModuleList([CausalAttentionHead(n_embd, head_size, block_size) for _ in range(num_heads)])

    def forward(self, x):
        # Concatenate outputs side-by-side along the channel/dimension axis
        return torch.cat([h(x) for h in self.heads], dim=-1)


class Phase3BaselineModel(nn.Module):
    """
    Combines Phase 1, Phase 2, and Phase 3 together.
    """
    def __init__(self, vocab_size, n_embd, block_size, num_heads, head_size):
        super().__init__()
        # Phase 2: Token and Position Embedding Tables
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        # Phase 3: Multi-Head Attention layer
        self.attention_mechanism = MultiHeadAttention(num_heads, head_size, n_embd, block_size)
        
        # Final output layer to map back to vocabulary space
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        
        # 1. Look up Token and Position Embeddings
        tok_emb = self.token_embedding_table(idx) # Shape: (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T)) # Shape: (T, n_embd)
        x = tok_emb + pos_emb # Combined representation: (B, T, n_embd)
        
        # 2. Pass through parallel Attention Heads
        x = self.attention_mechanism(x) # Shape: (B, T, n_embd)
        
        # 3. Project back to vocabulary dimensions (Logits)
        logits = self.lm_head(x) # Shape: (B, T, vocab_size)
        return logits