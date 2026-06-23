import torch
from model import Phase3BaselineModel


secret_message = "O God!"
chars = sorted(list(set(secret_message)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# Convert input text to integer indices
encoded_list = encode(secret_message)
# Wrap into a 2D Batch Tensor: Shape (Batch=1, Time/Tokens=6)
X_input = torch.tensor([encoded_list], dtype=torch.long)


block_size = 6   
n_embd = 16     
num_heads = 4    
head_size = 4    


model = Phase3BaselineModel(vocab_size, n_embd, block_size, num_heads, head_size)


print("--- Architecture Shape Check ---")
print(f"1. Raw Input Text Array Shape: {X_input.shape}")

logits = model(X_input)
print(f"2. Final Decoded Output Logits Shape: {logits.shape}")
print("\nSuccess! The network seamlessly transformed integers into contextualized matrix dimensions.")