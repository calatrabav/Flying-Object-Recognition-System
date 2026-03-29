import torch
import torch.nn as nn
import numpy as np
from preprocessing import get_training_data
from utils.triplet_loader import prepare_triplet_loader
from model_cnn import get_model
import config

def evaluate_accuracy(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    
    pos_dists = []
    neg_dists = []

    with torch.no_grad():
        for anchor, positive, negative in dataloader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            
            anchor_emb = model(anchor)
            positive_emb = model(positive)
            negative_emb = model(negative)
            
            # Calculate Euclidean distances
            pos_dist = torch.norm(anchor_emb - positive_emb, p=2, dim=1)
            neg_dist = torch.norm(anchor_emb - negative_emb, p=2, dim=1)
            
            # A triplet is "correct" if d(a, p) < d(a, n)
            correct += (pos_dist < neg_dist).sum().item()
            total += anchor.size(0)
            
            pos_dists.extend(pos_dist.cpu().numpy())
            neg_dists.extend(neg_dist.cpu().numpy())
            
    accuracy = correct / total
    avg_pos_dist = np.mean(pos_dists)
    avg_neg_dist = np.mean(neg_dists)
    
    return accuracy, avg_pos_dist, avg_neg_dist

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Data
    print("Loading validation data...")
    _, val_subset = get_training_data()
    val_loader = prepare_triplet_loader(val_subset, batch_size=config.BATCH_SIZE)

    # 2. Load Model
    print("Loading best model...")
    model = get_model(
        dropout_rate=config.DROPOUT_RATE,
        num_filters_list=config.NUM_FILTERS_LIST,
        fc1_size=config.FC1_SIZE
    ).to(device)
    
    # Load weights
    try:
        model.load_state_dict(torch.load("best_model.pth"))
        print("Model loaded successfully.")
    except FileNotFoundError:
        print("Error: 'best_model.pth' not found. Train the model first!")
        return

    # 3. Evaluate
    print("Evaluating...")
    accuracy, avg_pos, avg_neg = evaluate_accuracy(model, val_loader, device)
    
    print("\n--- Evaluation Results ---")
    print(f"Triplet Accuracy: {accuracy*100:.2f}%")
    print(f"Avg Positive Distance: {avg_pos:.4f}")
    print(f"Avg Negative Distance: {avg_neg:.4f}")
    print(f"Margin: {config.MARGIN}")
    
    if avg_neg > avg_pos:
        print("SUCCESS: Positives are closer than negatives on average.")
    else:
        print("NOTE: The model is struggling to separate classes.")

if __name__ == "__main__":
    main()