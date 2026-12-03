"""Small Transformer with optional per-step numeric values and categories."""
import torch
from torch import nn


class EventTransformer(nn.Module):
    def __init__(self, k=30, numeric_dim=0, category_sizes=(), *,
                 d_model=64, layers=2, heads=4, ff=128, dropout=0.1):
        super().__init__()
        if k < 1:
            raise ValueError('k must be positive')
        self.k = k
        # Event IDs 1..14 follow CLASSES; zero is left padding.
        self.embedding = nn.Embedding(15, d_model, padding_idx=0)
        # Learned positions distinguish older events from the current event.
        self.positions = nn.Embedding(k, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=ff, dropout=dropout,
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, 14)

        self.categories = nn.ModuleList([nn.Embedding(size, 4, padding_idx=0)
                                         for size in category_sizes])
        extra_dim = numeric_dim + 4 * len(category_sizes)
        self.step_projection = nn.Linear(extra_dim, d_model) if extra_dim else None

    def forward(self, events, numeric=None, categorical=None):
        if events.ndim != 2 or events.shape[1] != self.k:
            raise ValueError('Expected event windows with shape (N, k)')
        # A real current event prevents fully masked rows and undefined attention.
        if (events[:, -1] == 0).any():
            raise ValueError('The last position must contain a real event')
        padding_mask = events == 0
        positions = torch.arange(self.k, device=events.device)
        embedded = self.embedding(events) + self.positions(positions)
        if self.step_projection is not None:
            parts = [numeric] if numeric is not None else []
            for i, embedding in enumerate(self.categories):
                parts.append(embedding(categorical[:, :, i]))
            extra = self.step_projection(torch.cat(parts, dim=-1))
            # Remove the projection bias at PAD positions too.
            embedded = embedded + extra.masked_fill(padding_mask.unsqueeze(-1), 0)
        # Ignore PAD keys/values in every layer. No causal mask is needed: all
        # input events are already observed, and only the last position predicts.
        encoded = self.encoder(embedded, src_key_padding_mask=padding_mask)
        return self.output(self.norm(encoded)[:, -1])
