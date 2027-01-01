"""One vector for the text of a whole word, and the conditional BatchNorm that reads it.

Every picture is scaled until the word fills its height, so the size of a letter depends on the other
letters: "w" is tall in "was" and low in "with". The convolutions of G only see the nearest letters.
GANwriting (Kang et al., ECCV 2020) gives the whole text to the AdaIN layers of its first decoder blocks.
Here the letters are pooled instead of concatenated, so the word length is free and padding has no effect.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WordText(nn.Module):
    """Letters of a word -> one vector with root mean square 1."""
    def __init__(self, n_class, dim):
        super().__init__()
        self.letters = nn.Linear(n_class, dim, bias=False)  # a learned vector per letter
        self.mix = nn.Linear(dim, dim)
        nn.init.normal_(self.letters.weight)

    def forward(self, one_hot, lengths):
        """one_hot: word x letter x class, zero after the last letter."""
        positions = torch.arange(one_hot.size(1), device=one_hot.device)
        padding = positions[None, :] >= lengths.to(one_hot.device)[:, None]
        # Maximum, not mean: one tall letter must count as much in "something" as in "to".
        word = self.letters(one_hot).masked_fill(padding[..., None], -torch.inf).amax(1)
        word = F.leaky_relu(self.mix(word), 0.2)
        return word * (word.square().mean(1, keepdim=True) + 1e-8).rsqrt()


class WordScale(nn.Module):
    """Gain and bias per channel after a BatchNorm layer, from the word and the writer style.

    With the BatchNorm before it this is conditional BatchNorm. It starts as the plain BatchNorm.
    """
    def __init__(self, channels, word_dim, style_dim):
        super().__init__()
        self.scale = nn.Linear(word_dim + style_dim, 2 * channels)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, x, word, style):
        gain, bias = self.scale(torch.cat((word, style), 1))[:, :, None, None].chunk(2, 1)
        return x * (1 + gain) + bias
