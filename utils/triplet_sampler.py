# Logic to select effective triplets for training.
from collections import defaultdict
import random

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