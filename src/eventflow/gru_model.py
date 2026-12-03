"""Small GRU with optional per-step numeric values and category embeddings."""
import torch
from torch import nn


class EventGRU(nn.Module):
    def __init__(self, numeric_dim=0, category_sizes=(), *,
                 embedding=16, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        # Padding has a fixed zero embedding; 1..14 follow CLASSES.
        self.embedding = nn.Embedding(15, embedding, padding_idx=0)
        self.gru = nn.GRU(
            embedding + numeric_dim + 4 * len(category_sizes), hidden,
            num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        # Recurrent dropout only applies between layers. This also regularizes the final state.
        self.final_dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, 14)

        self.categories = nn.ModuleList([nn.Embedding(size, 4, padding_idx=0)
                                         for size in category_sizes])

    def forward(self, events, numeric=None, categorical=None):
        parts = [self.embedding(events)]
        if numeric is not None:
            parts.append(numeric)
        for i, embedding in enumerate(self.categories):
            parts.append(embedding(categorical[:, :, i]))
        embedded = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        _, hidden = self.gru(embedded)
        # The final state summarizes the observed window, including its current event.
        return self.output(self.final_dropout(hidden[-1]))
