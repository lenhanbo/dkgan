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


def writer_nce(pred, target, writer_ids, temperature, keep=None, detach=True):
    """One paired real key per query. Exclude all other words by the same writer.

    keep: mask of the queries that count. detach=False also trains the keys.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    if detach:
        target = target.detach()
    similarities = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T
    exclude = writer_ids[:, None].eq(writer_ids[None, :])
    exclude.fill_diagonal_(False)
    logits = (similarities / temperature).masked_fill(exclude, float('-inf'))
    labels = torch.arange(writer_ids.numel(), device=writer_ids.device)
    if keep is not None:
        if not keep.any():
            return pred.sum() * 0
        logits, labels = logits[keep], labels[keep]
    return F.cross_entropy(logits, labels)


def real_word_nce(writer, words, others, writer_ids, temperature, keep):
    """Train the writer network on real words: two different words by one hand are a pair.

    words and others are (images, widths). One pass, so both share the batch statistics.
    Returns the loss and the features of words, for the writer classifier.
    """
    width = max(images.size(-1) for images, _ in (words, others))
    images = torch.cat([F.pad(x, (0, width - x.size(-1)), value=-1.) for x, _ in (words, others)])
    features, keys = writer.writer_features(images, torch.cat((words[1], others[1]))).chunk(2)
    return writer_nce(features, keys, writer_ids, temperature, keep, detach=False), features


def word_features(writer, *sets):
    """Writer features of each (images, widths), every word cropped to its own width."""
    groups = {}
    for s, (_, widths) in enumerate(sets):
        for i, width in enumerate(widths.tolist()):
            groups.setdefault(width, []).append((s, i))
    out = [[None] * len(widths) for _, widths in sets]
    with frozen_eval(writer):
        for width, members in groups.items():
            images = torch.stack([sets[s][0][i, ..., :width] for s, i in members])
            lens = torch.full((len(members),), width, device=images.device)
            for (s, i), feature in zip(members, writer.writer_features(images, lens)):
                out[s][i] = feature
    return [torch.stack(rows) for rows in out]


def other_word_nce(writer, others, generated, writer_ids, temperature, min_width):
    """Supervise G with a real word by the writer that G was not shown.

    others: (images, widths) of the real words. generated: list of (images, widths),
    row i written in the style of writer i. Copying the reference is not enough here.
    """
    keys, *queries = word_features(writer, others, *generated)
    losses = [writer_nce(query, keys, writer_ids, temperature, widths >= min_width)
              for query, (_, widths) in zip(queries, generated)]
    return torch.stack(losses).mean()


def ink_rows(images, widths, paper=0.15):
    """Share of the ink of each word in every pixel row, [batch, height].

    Images are 1 on white paper and -1 on black ink. Batch padding is also -1,
    so columns past the word width must not count. Ink below paper is the grey
    of the scanned page and counts as zero.
    """
    if images.size(1) != 1:
        raise ValueError("Expected one image channel")
    ink = (1 - images[:, 0].float()) / 2
    ink = ink.masked_fill(ink < paper, 0)
    inside = torch.arange(ink.size(-1), device=ink.device) < widths.to(ink.device)[:, None]
    rows = (ink * inside[:, None]).sum(-1)
    return rows / rows.sum(1, keepdim=True).clamp(min=1e-6)


def ink_row_loss(pred, target, widths):
    """Mean number of pixels the ink of pred must move up or down to match target.

    Wasserstein-1 distance between two distributions on a line, which is the
    area between their cumulative sums (as in scipy.stats.wasserstein_distance).
    It sees words written too small. The feature losses hardly do.
    """
    if pred.shape != target.shape:
        raise ValueError("Expected the same text and width in both images")
    gap = ink_rows(pred, widths) - ink_rows(target.detach(), widths)
    return gap.cumsum(1).abs().sum(1).mean()


def letter_cells(feature_map, letters, weights=None):
    """[batch, letter, dim] from a word feature map.

    weights: ctc_weights [batch, letter, column], one column per feature column.
    Without them every letter owns an equal share of the columns, because IAM
    words are normalized to char_width per letter.
    """
    if weights is not None:
        if weights.shape != (feature_map.size(0), letters, feature_map.size(-1)):
            raise ValueError("Letter weights must match the feature columns")
        return torch.einsum('bcht,blt->blch', feature_map, weights.to(feature_map)).flatten(2)
    if feature_map.size(-1) % letters:
        raise ValueError("Feature columns must divide evenly between letters")
    return feature_map.unflatten(-1, (letters, -1)).mean(-1).permute(0, 3, 1, 2).flatten(2)


def letter_style(pred, target, letters, writer_ids):
    """Style of single letters: pred[i] was generated from the word containing target[i].

    pull: distance to the paired real letter.
    push: only when the same letter by another writer is closer than the paired
    one, so writers with a similar style are not driven apart.
    """
    target = target.detach()
    own = F.cosine_similarity(pred, target, dim=-1)
    others = letters[:, None].eq(letters[None]) & writer_ids[:, None].ne(writer_ids[None])
    # -1 is the lowest cosine: letters without another writer get no push.
    closest = (F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T
               ).masked_fill(~others, -1).amax(1)
    return (1 - own).mean(), (closest - own).clamp(min=0).mean()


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
                          recognizer=None, writer=None, writer_ids=None, temperature=0.1,
                          word_style=True, letters=False, aligner=None):
    """With a writer, word_style returns writer_nce and letters returns letter_pull and letter_push.

    aligner: recognizer that locates the letters by CTC, separately in the real
    and the generated word. None uses equal cells.
    """
    if writer is not None and (writer_ids is None or writer_ids.shape != widths.shape):
        raise ValueError("Writer InfoNCE requires one writer ID per word")
    if real.shape != recon.shape or not torch.equal(widths, lengths * char_width):
        raise ValueError("Expected aligned IAM word widths for reconstruction")
    groups = {}
    for i, length in enumerate(lengths.tolist()):
        groups.setdefault(length, []).append(i)
    targets, predictions, grouped_ids, distances = [], [], [], []
    cells = []  # per width group: generated letters, real letters, labels, writers
    # Crop before either CNN so even boundary features ignore batch padding.
    with frozen_eval(recognizer, writer, aligner):
        for n, indices in groups.items():
            idx = torch.tensor(indices, device=real.device)
            w = n * char_width
            pair = torch.cat((real.detach()[..., :w].index_select(0, idx),
                              recon[..., :w].index_select(0, idx)))
            if writer is not None:
                features, style_map = writer.writer_features(
                    pair, widths.index_select(0, idx).repeat(2), return_map=True)
                if letters:
                    where = None
                    if aligner is not None:
                        with torch.no_grad():
                            logits, _ = aligner(pair, return_features=True)
                        where = ctc_weights(logits[:, :w // aligner.len_scale],
                                            labels.index_select(0, idx)[:, :n].repeat(2, 1))
                    ref, pred = letter_cells(style_map, n, where).flatten(0, 1).chunk(2)
                    cells.append((pred, ref, labels.index_select(0, idx)[:, :n].flatten(),
                                  writer_ids.index_select(0, idx).repeat_interleave(n)))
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
    if cells:
        losses['letter_pull'], losses['letter_push'] = letter_style(*map(torch.cat, zip(*cells)))
    if targets and word_style:
        losses['writer_nce'] = writer_nce(torch.cat(predictions), torch.cat(targets),
                                          torch.cat(grouped_ids), temperature)
    return losses
