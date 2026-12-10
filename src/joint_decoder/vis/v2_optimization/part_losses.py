"""Isolated part-loss experiments; the production v2 loss is unchanged.

``baseline`` reproduces the original sampling and cosine objective exactly.
``contrast`` is one class-balanced supervised contrastive objective.  It uses
the same points, but learns relative similarities instead of asking every
different part to be orthogonal.  It introduces no additional auxiliary loss.
``hinge`` preserves the baseline's same-part compactness term and changes only
its negative term to mean(relu(cosine - margin)**2), with margin=0.2.

Recommended first experiment: mode="contrast", temperature=0.1, scale=1.0.
Multiplication by temperature keeps the derivative with respect to cosine
similarity on an order-one scale (ordinary cross entropy introduces 1/tau).
The denominator gives each part equal total weight, and the outer reduction
also gives each part equal weight, including parts with few surface samples.
"""

from collections.abc import Mapping

import torch
from torch.nn import functional as F


def _option(config, name, default):
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _sample(labels, valid, samples_per_part, max_pair_points, seed):
    columns = torch.unique(labels[valid])
    if not len(columns):
        raise ValueError("no surface-supported point")
    # Keep the original baseline's budget validation and sampling order.
    if len(columns) > max_pair_points // 2:
        raise ValueError("pair budget too small to represent all parts")
    count = min(samples_per_part, max_pair_points // len(columns))
    generator = None
    if seed is not None:
        generator = torch.Generator(device=labels.device)
        generator.manual_seed(int(seed))
    selected = []
    for part in columns:
        ids = torch.where(valid & (labels == part))[0]
        order = torch.randperm(len(ids), device=ids.device, generator=generator)
        selected.append(ids[order[:count]])
    return torch.cat(selected)


def _part_mean(values, inverse, count):
    sums = torch.zeros(count, device=values.device, dtype=values.dtype)
    sizes = torch.zeros_like(sums)
    sums.scatter_add_(0, inverse, values)
    sizes.scatter_add_(0, inverse, torch.ones_like(values))
    present = sizes > 0
    return (sums[present] / sizes[present]).mean()


def part_loss(embeddings, labels, mode="baseline", config=None, seed=None,
              valid=None, *, temperature=None, scale=None, margin=None):
    """Return ``(scalar_loss, metrics)`` for one object's point embeddings.

    Args:
        embeddings: [N, D], any floating dtype; cosine calculations use FP32.
        labels: [N] integer instance-part labels, or [N, K] probabilities.
        mode: ``baseline``, ``contrast``, or ``hinge``.
        config: mapping/namespace with samples_per_part (128), max_pair_points
            (2048), contrast_temperature (0.1), contrast_scale (1.0), and
            hinge_margin (0.2).
        seed: independent local RNG seed. None consumes the global RNG exactly
            like the original loss. A seed does not alter the global RNG.
        valid: optional [N] bool mask. Negative integer labels are invalid.
        temperature, scale: optional explicit overrides for contrast mode.
        margin: optional explicit override for hinge mode, in [-1, 1].

    All metrics are detached; ``positive`` and ``negative`` always report the
    original objective's two terms, allowing comparison across experiments.
    A one-part object has zero contrast loss because there is no distinction
    to learn. Singleton parts remain negative candidates but cannot anchor a
    same-part contrast. This avoids inventing duplicate positive samples.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [N, D]")
    if labels.ndim == 2:
        labels = labels.argmax(-1)
    labels = labels.to(device=embeddings.device, dtype=torch.long)
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError("labels must have shape [N] or [N, K]")
    if valid is None:
        valid = labels >= 0
    else:
        valid = valid.to(device=labels.device, dtype=torch.bool) & (labels >= 0)
    samples_per_part = int(_option(config, "samples_per_part", 128))
    max_pair_points = int(_option(config, "max_pair_points", 2048))
    if samples_per_part < 1 or max_pair_points < 2:
        raise ValueError("positive sampling budgets are required")
    selected = _sample(labels, valid, samples_per_part, max_pair_points, seed)
    parts = labels[selected]
    z = F.normalize(embeddings[selected].float(), dim=-1, eps=1e-6)
    similarity = z @ z.T
    same = parts[:, None] == parts[None, :]
    off = ~torch.eye(len(selected), dtype=torch.bool, device=z.device)
    positive, negative = same & off, ~same & off
    # Keep these operations identical to losses.metric_loss for exact baseline.
    pos = ((1 - similarity).square() * positive).sum() / positive.sum().clamp_min(1)
    neg = (similarity.square() * negative).sum() / negative.sum().clamp_min(1)
    metrics = {
        "positive": pos.detach(), "negative": neg.detach(),
        "same_cosine": (similarity * positive).sum().detach() / positive.sum().clamp_min(1),
        "different_cosine": (similarity * negative).sum().detach() / negative.sum().clamp_min(1),
        "pair_points": len(selected),
    }
    if mode == "baseline":
        return pos + neg, metrics
    if mode == "hinge":
        threshold = float(margin if margin is not None else
                          _option(config, "hinge_margin", 0.2))
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("hinge margin must be in [-1, 1]")
        # Use the identical pair mask and denominator as the original negative
        # term. Inactive/easy pairs still count in the mean, so sampling or the
        # number of currently active pairs cannot amplify the loss scale.
        hinge_negative = ((similarity - threshold).relu().square() * negative).sum() / negative.sum().clamp_min(1)
        metrics.update({"hinge_negative": hinge_negative.detach(),
                        "hinge_margin": threshold,
                        "negative_active_fraction": ((similarity > threshold) & negative).sum().detach()
                            / negative.sum().clamp_min(1)})
        return pos + hinge_negative, metrics
    if mode not in {"contrast", "prototype"}:
        raise ValueError(f"unknown part loss mode: {mode}")

    tau = float(temperature if temperature is not None else
                _option(config, "contrast_temperature", 0.1))
    multiplier = float(scale if scale is not None else
                       _option(config, "contrast_scale", 1.0))
    if tau <= 0 or multiplier <= 0:
        raise ValueError("contrast temperature and scale must be positive")
    _, inverse, counts = torch.unique(parts, return_inverse=True, return_counts=True)
    anchor_valid = positive.any(dim=-1)
    if mode == 'prototype':
        if len(counts) < 2 or not anchor_valid.any():
            loss = embeddings.sum() * 0.
        else:
            # A single leave-one-out prototype classification objective. GT
            # prototypes exist only in training, never in network inference.
            sums = z.new_zeros((len(counts), z.shape[1]))
            sums.index_add_(0, inverse, z)
            prototypes = F.normalize(sums, dim=-1, eps=1e-6)
            logits = z @ prototypes.T
            own_without_self = F.normalize(sums[inverse] - z, dim=-1, eps=1e-6)
            own_cosine = (z * own_without_self).sum(-1)
            logits = logits.scatter(1, inverse[:, None], own_cosine[:, None])
            per_anchor = F.cross_entropy(logits[anchor_valid] / tau,
                                         inverse[anchor_valid], reduction='none') * tau
            loss = multiplier * _part_mean(per_anchor, inverse[anchor_valid], len(counts))
        metrics.update(prototype=loss.detach(), temperature=tau,
                       anchor_parts=int(torch.unique(inverse[anchor_valid]).numel()))
        return loss, metrics
    if len(counts) < 2 or not anchor_valid.any():
        loss = embeddings.sum() * 0.0
    else:
        # Every candidate part has total denominator weight one. The anchor's
        # own part excludes self, so its candidate count is one smaller.
        candidate_counts = counts[inverse][None, :] - same.to(counts.dtype)
        logits = similarity / tau - candidate_counts.clamp_min(1).float().log()
        logits = logits.masked_fill(~off, -torch.inf)
        positive_mean = (similarity * positive).sum(-1) / positive.sum(-1).clamp_min(1)
        # Weighted supervised contrastive CE; tau removes the arbitrary 1/tau
        # gradient amplification while preserving which constraints are hard.
        per_anchor = tau * torch.logsumexp(logits, dim=-1) - positive_mean
        loss = multiplier * _part_mean(per_anchor[anchor_valid],
                                      inverse[anchor_valid], len(counts))
    metrics.update({"contrast": loss.detach(), "temperature": tau,
                    "contrast_scale": multiplier,
                    "anchor_parts": int(torch.unique(inverse[anchor_valid]).numel())})
    return loss, metrics
