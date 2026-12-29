"""Give every training word a second, different word by the same writer."""
import numpy as np
import torch
from torch.utils.data import Dataset

from lib.datasets import Hdf5Dataset

# Lone punctuation and one or two letters say almost nothing about a hand.
MIN_LETTERS = 3


class WriterPairs(Dataset):
    """Wrap a word dataset. Item: image, label, writer, (image, label, writer) of the partner."""

    def __init__(self, dataset, min_letters=MIN_LETTERS):
        self.dataset = dataset
        self.texts = [''.join(chr(int(c)) for c in dataset.lbs[s:s + n]).lower()
                      for s, n in zip(dataset.lb_seek_idxs, dataset.lb_lens)]
        self.writers = np.asarray(dataset.wids)
        clear = np.array([sum(c.isalnum() for c in t) >= min_letters for t in self.texts])
        self.partners = {}
        for writer in np.unique(self.writers).tolist():
            indices = np.flatnonzero((self.writers == writer) & clear)
            if len({self.texts[i] for i in indices}) < 2:
                raise ValueError(f"Writer {writer} needs two different words of {min_letters}+ letters")
            self.partners[writer] = indices

    def __len__(self):
        return len(self.dataset)

    def partner(self, index):
        """Random word by the same writer with another text. Torch seeds each loader worker."""
        indices = self.partners[self.writers[index].item()]
        while True:
            other = int(indices[torch.randint(len(indices), ()).item()])
            if self.texts[other] != self.texts[index]:
                return other

    def __getitem__(self, index):
        return (*self.dataset[index], self.dataset[self.partner(index)])

    @staticmethod
    def collect_fn(batch):
        """The usual five tensors, then images and widths of the partners in the same order."""
        words = Hdf5Dataset.collect_fn([item[:3] for item in batch])
        images, widths, *_ = Hdf5Dataset.collect_fn([item[3] for item in batch])
        return (*words, images, widths)
