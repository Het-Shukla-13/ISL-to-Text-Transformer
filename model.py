"""The sign-to-text transformer, written from scratch.

Shapes used in the comments:
    B = clips in the batch, T = frames, L = word pieces, D = d_model, H = heads

Masks are True where there is real content and False where there is padding.
"""
import math

import torch
import torch.nn as nn

from data.pose import num_channels, num_points, parts
from data.tokenizer import PAD


class MultiHeadAttention(nn.Module):
    """Each position gathers information from the positions it finds relevant.

    query: what am I looking for?   key: what do I contain?   value: what do I share?
    Several heads do this side by side, so each can look for something different.
    """

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.to_query = nn.Linear(d_model, d_model)
        self.to_key = nn.Linear(d_model, d_model)
        self.to_value = nn.Linear(d_model, d_model)
        self.to_output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):                       # (B, N, D) -> (B, H, N, D/H)
        B, N, D = x.shape
        return x.view(B, N, self.num_heads, D // self.num_heads).transpose(1, 2)

    def forward(self, query_from, memory, mask, return_weights=False):
        q = self.split_heads(self.to_query(query_from))
        k = self.split_heads(self.to_key(memory))
        v = self.split_heads(self.to_value(memory))

        # How well does each query match each key? The division keeps scores moderate.
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        # A score of -inf becomes a weight of exactly 0: hidden positions are ignored.
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=-1)            # each row sums to 1

        mixed = self.dropout(weights) @ v           # (B, H, N, D/H)
        mixed = mixed.transpose(1, 2).reshape(query_from.shape)
        output = self.to_output(mixed)
        return (output, weights) if return_weights else output


class FeedForward(nn.Sequential):
    """Processes each position on its own, after attention has gathered information."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(d_ff, d_model))


class PositionalEncoding(nn.Module):
    """Adds a unique wave pattern per position, because attention ignores order."""

    def __init__(self, d_model, max_len):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        speed = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * speed)
        table[:, 1::2] = torch.cos(position * speed)
        self.register_buffer("table", table, persistent=False)

    def forward(self, x):
        return x + self.table[:x.size(1)]


class EncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attention = MultiHeadAttention(c.d_model, c.num_heads, c.dropout)
        self.feed_forward = FeedForward(c.d_model, c.d_ff, c.dropout)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask):
        # "x +" keeps the original and adds what was learned (a residual connection).
        y = self.norm1(x)
        x = x + self.dropout(self.attention(y, y, mask))
        return x + self.dropout(self.feed_forward(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(c.d_model) for _ in range(3))
        self.self_attention = MultiHeadAttention(c.d_model, c.num_heads, c.dropout)
        self.cross_attention = MultiHeadAttention(c.d_model, c.num_heads, c.dropout)
        self.feed_forward = FeedForward(c.d_model, c.d_ff, c.dropout)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, memory, text_mask, memory_mask):
        # 1. Look at the words written so far.
        y = self.norm1(x)
        x = x + self.dropout(self.self_attention(y, y, text_mask))
        # 2. Look at the signing.
        attended, weights = self.cross_attention(
            self.norm2(x), memory, memory_mask, return_weights=True)
        x = x + self.dropout(attended)
        # 3. Think about both.
        return x + self.dropout(self.feed_forward(self.norm3(x))), weights


class PoseEmbedding(nn.Module):
    """Baseline: one layer turns all points of a frame (75, or 121 with the face) into one vector."""

    def __init__(self, c):
        super().__init__()
        self.linear = nn.Linear(num_points(c) * num_channels(c), c.d_model)

    def forward(self, poses):                       # (B, T, points, C) -> (B, T, D)
        return self.linear(poses.flatten(2))


class PartEmbedding(nn.Module):
    """Improvement: body, each hand (and the face) get their own network, then are combined."""

    def __init__(self, c):
        super().__init__()
        self.layout = parts(c)
        self.parts = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear((part.stop - part.start) * num_channels(c), c.d_model),
                nn.GELU(), nn.LayerNorm(c.d_model))
            for name, part in self.layout.items()})
        self.combine = nn.Linear(len(self.layout) * c.d_model, c.d_model)

    def forward(self, poses):
        return self.combine(torch.cat(
            [self.parts[name](poses[:, :, part].flatten(2)) for name, part in self.layout.items()],
            dim=-1))


class ConvDownsample(nn.Module):
    """Improvement: two convolutions capture short movements, each halving the length."""

    def __init__(self, c):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(c.d_model, c.d_model, kernel_size=5, stride=2, padding=2)
            for _ in range(2))

    def forward(self, x, mask):
        for conv in self.convs:
            # Blank the padding first so it cannot leak into the last real frames.
            x = x * mask.unsqueeze(-1)
            x = nn.functional.gelu(conv(x.transpose(1, 2)).transpose(1, 2))
            mask = mask[:, ::2]
        return x, mask


class SignTranslator(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        c = config
        self.d_model = c.d_model
        self.pose_embedding = PartEmbedding(c) if c.use_part_embedding else PoseEmbedding(c)
        self.downsample = ConvDownsample(c) if c.use_conv_downsample else None
        self.word_embedding = nn.Embedding(vocab_size, c.d_model, padding_idx=PAD)
        self.pose_position = PositionalEncoding(c.d_model, c.max_frames)
        self.word_position = PositionalEncoding(c.d_model, c.max_tokens)
        self.encoder = nn.ModuleList(EncoderLayer(c) for _ in range(c.encoder_layers))
        self.decoder = nn.ModuleList(DecoderLayer(c) for _ in range(c.decoder_layers))
        self.encoder_norm = nn.LayerNorm(c.d_model)
        self.decoder_norm = nn.LayerNorm(c.d_model)
        self.dropout = nn.Dropout(c.dropout)

        nn.init.normal_(self.word_embedding.weight, std=c.d_model ** -0.5)
        with torch.no_grad():
            self.word_embedding.weight[PAD].zero_()

    def encode(self, poses, pose_mask):
        """Watch the clip. poses: (B, T, 75, C), pose_mask: (B, T)."""
        x = self.pose_embedding(poses)
        if self.downsample is not None:
            x, pose_mask = self.downsample(x, pose_mask)
        x = self.dropout(self.pose_position(x))
        # The mask comes from the true clip lengths. The old model tried to find
        # padding by looking for zeros after this point, when none were left.
        attention_mask = pose_mask[:, None, None, :]
        for layer in self.encoder:
            x = layer(x, attention_mask)
        return self.encoder_norm(x), pose_mask

    def decode(self, tokens, memory, memory_mask, return_attention=False):
        """Score the next word piece at every position. tokens: (B, L)."""
        length = tokens.size(1)
        # Position i may look at positions 0..i only, never at the answer ahead.
        no_peeking = torch.ones(length, length, dtype=torch.bool, device=tokens.device).tril()
        # Padding only ever follows the sentence, so no_peeking already hides it
        # from every real word piece.
        x = self.word_embedding(tokens) * math.sqrt(self.d_model)
        x = self.dropout(self.word_position(x))
        for layer in self.decoder:
            x, attention = layer(x, memory, no_peeking, memory_mask[:, None, None, :])
        # Reuse the word vectors to score words: far fewer weights to memorize with.
        scores = self.decoder_norm(x) @ self.word_embedding.weight.T
        return (scores, attention) if return_attention else scores

    def forward(self, poses, pose_mask, tokens):
        memory, memory_mask = self.encode(poses, pose_mask)
        return self.decode(tokens, memory, memory_mask)
