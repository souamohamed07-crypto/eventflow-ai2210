"""Select an accelerator when available and keep smoke tests on CPU."""
import torch


def training_device(*, cpu_only=False):
    if cpu_only:
        return torch.device('cpu')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
