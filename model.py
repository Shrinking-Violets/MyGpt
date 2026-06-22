import torch
import torch.nn.functional as F

text = """
O God, O God!
How weary, stale, flat and unprofitable,
Seem to me all the uses of this world!
"""
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return ''.join([itos[i] for i in l])

secret_message = "O God!"
encode_message = encode(secret_message)

X = torch.tensor(encode_message, dtype=torch.long)

vocab_size = len(stoi)
n_emnd = 16

C = torch.randn((vocab_size, n_emnd))

emb = C[X]
print(f"Embedding shape: {emb.shape}")
print(f"The vector for 'O' (the first character) is:\n{emb[0]}")

torch.manual_seed(1337)
B, T, C, = 1, 6, 16
X = torch.randn(B, T, C)
head_size = 8

Wq = torch.randn((C, head_size))
Wk = torch.randn((C, head_size))
Wv = torch.randn((C, head_size))

Q = X @ Wq
K = X @ Wk
V = X @ Wv

wei = Q @ K.transpose(-2, -1)
wei = wei * (head_size ** -0.5)

tril = torch.tril(torch.ones(T, T))

wei = wei.masked_fill(tril == 0, float('-inf'))
print("Masked attention weights (before softmax):")
print(wei[0])

wei = F.softmax(wei, dim=-1)
print("\nFinal attention weights (after softmax):")
print(wei[0])

out = wei @ V
