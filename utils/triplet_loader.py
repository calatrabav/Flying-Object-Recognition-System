import sys
from pathlib import Path

# Add parent directory to path for imports to work when running directly
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader, Dataset
from utils.triplet_sampler import generate_triplets
import config


class TripletDataset(Dataset):
    def __init__(self, subset, triplets):
        self.subset = subset
        self.triplets = triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        anchor_idx, pos_idx, neg_idx = self.triplets[idx]
        
        anchor_img, _ = self.subset[anchor_idx]
        pos_img, _ = self.subset[pos_idx]
        neg_img, _ = self.subset[neg_idx]
        
        return anchor_img, pos_img, neg_img


class BatchDataset(Dataset):
    """Wrapper around a Subset or Dataset to return (image, label) pairs for online mining."""
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return img, label


def get_labels_from_subset(subset):
    """Helper to extract labels from possibly nested Subsets without loading images."""
    indices = list(range(len(subset)))
    dataset = subset
    while hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        indices = [dataset.indices[i] for i in indices]
        dataset = dataset.dataset
        
    if hasattr(dataset, "targets"):
        return [dataset.targets[i] for i in indices]
    else:
        # Fallback
        return [subset[i][1] for i in range(len(subset))]

def prepare_triplet_loader(subset, batch_size=32, mode='offline'):
    """
    Prepare a DataLoader for triplet training.

    Modes:
      - 'offline': pre-generate triplets and return a DataLoader yielding (anchor, pos, neg)
      - 'online' : return a standard DataLoader yielding batches of (images, labels) so
                   training code can compute embeddings and perform batch-hard mining.
    """
    if mode == 'online':
        batch_dataset = BatchDataset(subset)
        return DataLoader(
            batch_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
            persistent_workers=config.PERSISTENT_WORKERS,
            prefetch_factor=config.PREFETCH_FACTOR,
        )

    # offline (default) behaviour
    labels = get_labels_from_subset(subset)
    triplets_indices = generate_triplets(labels)
    triplet_dataset = TripletDataset(subset, triplets_indices)
    return DataLoader(
        triplet_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=config.PERSISTENT_WORKERS,
        prefetch_factor=config.PREFETCH_FACTOR,
    )
