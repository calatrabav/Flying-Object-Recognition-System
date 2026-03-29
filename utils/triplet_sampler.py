# Logic to select effective triplets for training.
from collections import defaultdict
import random
import torch
import numpy as np


def generate_triplets(labels):
    """
    Generate triplets (anchor, positive, negative) based on class labels.The goal is to learn an embedding function f 
    such that the distance between the anchor and the positive is smaller than the 
    distance between the anchor and the negative, by at least a margin α.

    Args:
        labels (list): List of class labels for the dataset samples.

    Returns:
        list: List of triplets represented as tuples of indices (anchor_idx, positive_idx, negative_idx).
    """  
    # Map each label to the list of indices with that label
    label_to_indices = defaultdict(list)
    for idx, label in enumerate(labels):
        label_to_indices[label].append(idx)

    triplets = []
    num_samples = len(labels)

    for anchor_idx in range(num_samples):
        anchor_label = labels[anchor_idx]
        positive_indices = label_to_indices[anchor_label]
        negative_indices = [idx for idx in range(num_samples) if labels[idx] != anchor_label]

        if len(positive_indices) < 2 or len(negative_indices) == 0:
            continue  # Skip if not enough positives or negatives

        positive_idx = anchor_idx
        while positive_idx == anchor_idx:
            positive_idx = random.choice(positive_indices)

        negative_idx = random.choice(negative_indices)

        triplets.append((anchor_idx, positive_idx, negative_idx))

    return triplets


def batch_hard_triplets(embeddings, labels):
    """
    Given a batch of embeddings and corresponding labels, return triplets
    (anchor_idx, hardest_positive_idx, hardest_negative_idx) using batch-hard strategy.

    Args:
        embeddings (torch.Tensor): shape (B, D)
        labels (list or tensor): length B

    Returns:
        list of tuples: (i, pos_idx, neg_idx) indices within the batch
    """
    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.tensor(embeddings)

    device = embeddings.device
    labels = torch.tensor(labels, device=device)

    # pairwise distances (B, B)
    with torch.no_grad():
        # use squared distances for stability (still monotonic)
        dist = torch.cdist(embeddings, embeddings, p=2)

    B = embeddings.size(0)
    triplets = []

    for i in range(B):
        anchor_label = labels[i].item()

        # mask for positives and negatives (exclude self for positives)
        pos_mask = (labels == anchor_label)
        pos_mask[i] = False
        neg_mask = (labels != anchor_label)

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        # hardest positive: largest distance among positives
        pos_indices = torch.nonzero(pos_mask, as_tuple=False).squeeze(1)
        pos_dists = dist[i][pos_indices]
        hardest_pos_idx = pos_indices[torch.argmax(pos_dists)].item()

        # hardest negative: smallest distance among negatives
        neg_indices = torch.nonzero(neg_mask, as_tuple=False).squeeze(1)
        neg_dists = dist[i][neg_indices]
        hardest_neg_idx = neg_indices[torch.argmin(neg_dists)].item()

        triplets.append((i, hardest_pos_idx, hardest_neg_idx))

    return triplets


def batch_hard_loss(embeddings, labels, margin=0.2, reduction='mean'):
    """
    Compute the batch-hard triplet loss directly from embeddings and labels.
    Returns loss (tensor) and statistics (accuracy, avg_pos_dist, avg_neg_dist).
    """
    device = embeddings.device
    labels = torch.tensor(labels, device=device)
    dist = torch.cdist(embeddings, embeddings, p=2)

    losses = []
    correct = 0
    pos_dists_all = []
    neg_dists_all = []

    B = embeddings.size(0)
    for i in range(B):
        anchor_label = labels[i].item()
        pos_mask = (labels == anchor_label)
        pos_mask[i] = False
        neg_mask = (labels != anchor_label)

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        pos_indices = torch.nonzero(pos_mask, as_tuple=False).squeeze(1)
        neg_indices = torch.nonzero(neg_mask, as_tuple=False).squeeze(1)

        pos_dists = dist[i][pos_indices]
        neg_dists = dist[i][neg_indices]

        hardest_pos = torch.max(pos_dists)
        hardest_neg = torch.min(neg_dists)

        pos_dists_all.append(hardest_pos.item())
        neg_dists_all.append(hardest_neg.item())

        losses.append(torch.clamp(hardest_pos - hardest_neg + margin, min=0.0))
        correct += (hardest_pos < hardest_neg).item()

    if len(losses) == 0:
        loss = torch.tensor(0.0, device=device)
    else:
        loss = torch.stack(losses)
        if reduction == 'mean':
            loss = loss.mean()
        elif reduction == 'sum':
            loss = loss.sum()

    stats = {
        'triplet_accuracy': (correct / max(1, len(pos_dists_all))) if len(pos_dists_all) > 0 else 0.0,
        'avg_pos_dist': float(np.mean(pos_dists_all)) if len(pos_dists_all) > 0 else 0.0,
        'avg_neg_dist': float(np.mean(neg_dists_all)) if len(neg_dists_all) > 0 else 0.0,
    }

    return loss, stats