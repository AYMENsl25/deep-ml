
import torch
import math

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices."""
    Q = torch.matmul(X, W_q)
    K = torch.matmul(X, W_k)
    V = torch.matmul(X, W_v)

    return Q, K, V


def self_attention(Q, K, V):
    """
    Compute scaled dot-product self-attention.
    """

    # Step 1: Calculate attention scores
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # Step 2: Scale the scores
    d_k = K.shape[-1]
    scores = scores / math.sqrt(d_k)

    # Step 3: Apply Softmax
    attention_weights = torch.softmax(scores, dim=-1)

    # Step 4: Multiply by V
    output = torch.matmul(attention_weights, V)

    return output
