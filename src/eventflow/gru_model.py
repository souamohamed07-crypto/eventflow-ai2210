"""Small GRU with optional per-step numeric values and category embeddings."""
import torch
from torch import nn


class EventGRU(nn.Module):
    def __init__(self, numeric_dim=0, category_sizes=()):
        super().__init__()
        # Padding has a fixed zero embedding; 1..14 follow CLASSES.
        self.embedding = nn.Embedding(15, 16, padding_idx=0)
        self.gru = nn.GRU(16 + numeric_dim + 4 * len(category_sizes), 64, num_layers=1, batch_first=True)
        self.output = nn.Linear(64, 14)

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
        return self.output(hidden[-1])
