"""Reconstruction-only objectives for paired, width-normalized IAM words."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F


@torch.no_grad()
def ctc_weights(logits, labels):
    """Graves et al. (2006), log-space forward/backward for equal-length words.

    Return [batch, character occurrence, time]. Normalize each nonblank
    state's occupancy over time for pooling. No gradient through alignment.
    """
    batch, steps, _ = logits.shape
    length = labels.size(1)
    if not length or steps < length:
        raise ValueError("Insufficient frames for CTC alignment")
    states = labels.new_zeros(batch, 2 * length + 1, dtype=torch.long)
    states[:, 1::2] = labels
    emit = logits.float().log_softmax(-1).gather(
        2, states[:, None].expand(-1, steps, -1)).transpose(0, 1)
    # A two-state skip can only enter a different, nonblank character.
    neg = float('-inf')
    skip = F.pad(states[:, 2:] != states[:, :-2], (2, 0))
    alpha = emit[0].clone()
    alpha[:, 2:] = neg
    forward = [alpha]
    for frame in emit[1:]:
        one = F.pad(alpha[:, :-1], (1, 0), value=neg)
        two = F.pad(alpha[:, :-2], (2, 0), value=neg).masked_fill(~skip, neg)
        alpha = torch.logaddexp(torch.logaddexp(alpha, one), two) + frame
        forward.append(alpha)

    # beta excludes the current emission. Either final state may terminate.
    beta = torch.full_like(alpha, neg)
    beta[:, -2:] = 0
    backward = [beta]
    for frame in reversed(emit[1:].unbind()):
        nxt = beta + frame
        one = F.pad(nxt[:, 1:], (0, 1), value=neg)
        two = F.pad(nxt.masked_fill(~skip, neg)[:, 2:], (0, 2), value=neg)
        beta = torch.logaddexp(torch.logaddexp(nxt, one), two)
        backward.append(beta)
    log_joint = torch.stack(forward) + torch.stack(backward[::-1])
    # P(transcript) cancels when dividing each row by its time sum.
    scores = log_joint[:, :, 1::2].permute(1, 2, 0)
    return (scores - scores.logsumexp(-1, keepdim=True)).exp()


def writer_nce(pred, target, writer_ids, temperature):
    """One paired real key per query. Exclude all other words by the same writer."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    similarities = F.normalize(pred, dim=-1) @ F.normalize(target.detach(), dim=-1).T
    exclude = writer_ids[:, None].eq(writer_ids[None, :])
    exclude.fill_diagonal_(False)
    logits = (similarities / temperature).masked_fill(exclude, float('-inf'))
    return F.cross_entropy(logits, torch.arange(writer_ids.numel(), device=writer_ids.device))


@contextmanager
def frozen_eval(*models):
    # G step already freezes parameters. Also protect running statistics.
    modes = [(m, m.training) for m in models if m is not None]
    try:
        for model, _ in modes:
            model.eval()
        yield
    finally:
        for model, training in modes:
            model.train(training)


def reconstruction_losses(real, recon, widths, labels, lengths, char_width,
                          recognizer=None, writer=None, writer_ids=None, temperature=0.1):
    if writer is not None and (writer_ids is None or writer_ids.shape != widths.shape):
        raise ValueError("Writer InfoNCE requires one writer ID per word")
    if real.shape != recon.shape or not torch.equal(widths, lengths * char_width):
        raise ValueError("Expected aligned IAM word widths for reconstruction")
    groups = {}
    for i, length in enumerate(lengths.tolist()):
        groups.setdefault(length, []).append(i)
    targets, predictions, grouped_ids, distances = [], [], [], []
    # Crop before either CNN so even boundary features ignore batch padding.
    with frozen_eval(recognizer, writer):
        for n, indices in groups.items():
            idx = torch.tensor(indices, device=real.device)
            w = n * char_width
            pair = torch.cat((real.detach()[..., :w].index_select(0, idx),
                              recon[..., :w].index_select(0, idx)))
            if writer is not None:
                features = writer.writer_features(pair, widths.index_select(0, idx).repeat(2))
                ref, pred = features.chunk(2)
                # Keep the same width-group order for keys, queries and IDs.
                targets.append(ref.detach())
                predictions.append(pred)
                grouped_ids.append(writer_ids.index_select(0, idx))
            if recognizer is not None:
                text = labels.index_select(0, idx)[:, :n]
                logits, features = recognizer(pair, return_features=True)
                frames = w // recognizer.len_scale
                weights = ctc_weights(logits[:, :frames], text.repeat(2, 1))
                pooled = weights.bmm(features[:, :frames].float())
                ref, pred = pooled.chunk(2)
                distances.append(1 - F.cosine_similarity(pred, ref.detach(), dim=-1).flatten())
    losses = {}
    if distances:
        losses['ctc_fm'] = torch.cat(distances).mean()
    if targets:
        losses['writer_nce'] = writer_nce(torch.cat(predictions), torch.cat(targets),
                                          torch.cat(grouped_ids), temperature)
    return losses
