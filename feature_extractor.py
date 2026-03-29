"""
Feature Extraction Module
Loads the trained triplet model and extracts embeddings for all images in the dataset.
Saves embeddings and labels for k-NN classification.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
import pickle
import os
from tqdm import tqdm

from preprocessing import get_training_data
from model_cnn import get_model
import config


def extract_embeddings(model, dataloader, device):
    """
    Extract embeddings and labels from a dataloader.
    
    Args:
        model: Trained feature extraction model
        dataloader: DataLoader providing (image, label) pairs
        device: torch device (cuda/cpu)
    
    Returns:
        embeddings: numpy array of shape (N, embedding_dim)
        labels: numpy array of shape (N,)
    """
    model.eval()
    embeddings_list = []
    labels_list = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extracting embeddings"):
            images = images.to(device)
            
            # Get embeddings from the model
            embs = model(images)
            
            embeddings_list.append(embs.cpu().numpy())
            labels_list.append(labels.numpy())
    
    # Concatenate all batches
    embeddings = np.concatenate(embeddings_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    
    return embeddings, labels


def save_embeddings(embeddings, labels, output_dir="./embeddings"):
    """Save embeddings and labels to disk."""
    os.makedirs(output_dir, exist_ok=True)
    
    embeddings_path = os.path.join(output_dir, "embeddings.npy")
    labels_path = os.path.join(output_dir, "labels.npy")
    
    np.save(embeddings_path, embeddings)
    np.save(labels_path, labels)
    
    print(f"Embeddings saved to {embeddings_path}")
    print(f"Labels saved to {labels_path}")
    
    return embeddings_path, labels_path


def load_embeddings(output_dir="./embeddings"):
    """Load embeddings and labels from disk."""
    embeddings_path = os.path.join(output_dir, "embeddings.npy")
    labels_path = os.path.join(output_dir, "labels.npy")
    
    embeddings = np.load(embeddings_path)
    labels = np.load(labels_path)
    
    return embeddings, labels


def main():
    """Main feature extraction pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load the trained model
    print("\nLoading trained model from best_model.pth...")
    model = get_model(
        dropout_rate=config.DROPOUT_RATE,
        num_filters_list=config.NUM_FILTERS_LIST,
        fc1_size=config.FC1_SIZE
    )
    
    if not os.path.exists("best_model.pth"):
        print("ERROR: best_model.pth not found!")
        print("Please train the model first using train_triplet.py")
        return
    
    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    model = model.to(device)
    print("Model loaded successfully!")
    
    # 2. Load training and validation data
    print("\nLoading training and validation data...")
    train_dataset, val_dataset = get_training_data(val_split=0.2)
    
    # Combine train and val for feature extraction
    full_dataset = ConcatDataset([train_dataset, val_dataset])
    
    dataloader = DataLoader(
        full_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=config.PERSISTENT_WORKERS,
        prefetch_factor=config.PREFETCH_FACTOR,
    )
    
    print(f"Total samples: {len(full_dataset)}")
    
    # 3. Extract embeddings
    print("\nExtracting embeddings for all images...")
    embeddings, labels = extract_embeddings(model, dataloader, device)
    
    print(f"\nEmbeddings shape: {embeddings.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Unique classes: {np.unique(labels)}")
    
    # 4. Save embeddings
    print("\nSaving embeddings to disk...")
    save_embeddings(embeddings, labels, output_dir="./embeddings")
    
    # 5. Print statistics
    print("\n" + "="*50)
    print("Feature Extraction Summary")
    print("="*50)
    print(f"Total embeddings extracted: {len(embeddings)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Number of classes: {len(np.unique(labels))}")
    print(f"Class distribution:\n{np.bincount(labels)}")
    
    return embeddings, labels


if __name__ == "__main__":
    main()
