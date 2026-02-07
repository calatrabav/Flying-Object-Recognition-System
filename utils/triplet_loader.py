import torch
from torch.utils.data import DataLoader, Dataset
from utils.triplet_sampler import generate_triplets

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

def prepare_triplet_loader(subset, batch_size=32):
    # Extract labels from the subset efficiently
    labels = get_labels_from_subset(subset)
    
    # Generate triplet indices (0 to len(subset)-1)
    triplets_indices = generate_triplets(labels)
    
    # Create dataset wrapped around the subset
    triplet_dataset = TripletDataset(subset, triplets_indices)
    
    return DataLoader(triplet_dataset, batch_size=batch_size, shuffle=True)
