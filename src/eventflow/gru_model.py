"""Small event-only GRU trained from scratch."""
from torch import nn


class EventGRU(nn.Module):
    def __init__(self):
        super().__init__()
        # Padding has a fixed zero embedding; 1..14 follow CLASSES.
        self.embedding = nn.Embedding(15, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, num_layers=1, batch_first=True)
        self.output = nn.Linear(64, 14)

    def forward(self, events):
        _, hidden = self.gru(self.embedding(events))
        # The final state summarizes the observed window, including its current event.
        return self.output(hidden[-1])
