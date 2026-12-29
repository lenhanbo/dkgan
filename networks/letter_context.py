"""Let every letter seed of the generator see the letter before and after it."""
import torch
from torch import nn
from torch.nn import functional as F


class LetterContext(nn.Module):
    """Convolution over letter embeddings, as in the text encoder of Tacotron 2 (Shen et al., ICASSP 2018).

    One layer of width 3: only the direct neighbors. The result does not depend on the noise and
    is added to the seed. It starts at zero, so an untrained module does not change any image.
    """
    def __init__(self, n_class, out_features, dim=128):
        super().__init__()
        self.embed = nn.Embedding(n_class, dim)
        self.conv = nn.Conv1d(dim, dim, 3, padding=1)
        self.out = nn.Linear(dim, out_features)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, labels, lengths):
        """labels B,L -> B,L,out_features. No letter is all zeros, both before the word and in the padding."""
        valid = torch.arange(labels.size(1), device=labels.device)[None] < lengths.to(labels.device)[:, None]
        x = self.embed(labels.long().masked_fill(~valid, 0)) * valid[..., None]
        x = F.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return self.out(x) * valid[..., None]
