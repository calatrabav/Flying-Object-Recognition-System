import torch
import torch.nn as nn
import torch.optim as optim
from preprocessing import get_training_data
from model_cnn import get_model
from utils.triplet_loader import prepare_triplet_loader
from utils.triplet_sampler import batch_hard_loss
import config
import os

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for anchor, positive, negative in dataloader:
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
        
        optimizer.zero_grad()
        
        anchor_emb = model(anchor)
        positive_emb = model(positive)
        negative_emb = model(negative)
        
        loss = criterion(anchor_emb, positive_emb, negative_emb)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for anchor, positive, negative in dataloader:
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            
            anchor_emb = model(anchor)
            positive_emb = model(positive)
            negative_emb = model(negative)
            
            loss = criterion(anchor_emb, positive_emb, negative_emb)
            total_loss += loss.item()
            
    return total_loss / len(dataloader)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # enable cuDNN autotuner for potential speedups on fixed-size inputs
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    print(f"Using device: {device}")

    # 1. Load Data
    print("Loading data...")
    train_subset, val_subset = get_training_data()
    
    train_loader = prepare_triplet_loader(train_subset, batch_size=config.BATCH_SIZE, mode='online')
    val_loader = prepare_triplet_loader(val_subset, batch_size=config.BATCH_SIZE, mode='online')
    
    # 2. Initialize Model
    print("Initializing model...")
    model = get_model(
        dropout_rate=config.DROPOUT_RATE,
        num_filters_list=config.NUM_FILTERS_LIST,
        fc1_size=config.FC1_SIZE
    ).to(device)
    
    # 3. Setup Optimizer and Loss
    optimizer = optim.Adam(model.parameters(), lr=config.LR)
    criterion = nn.TripletMarginLoss(margin=config.MARGIN, p=2)
    
    # 4. Training Loop
    print(f"Starting training for {config.NUM_EPOCHS} epochs...")
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(config.NUM_EPOCHS):
        # TRAIN
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            embeddings = model(imgs)                       # (B, D)
            loss, _ = batch_hard_loss(embeddings, labels, margin=config.MARGIN)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss = train_loss / max(1, len(train_loader))

        # VALIDATE (batch-hard on val batches)
        model.eval()
        val_loss = 0.0
        val_accs = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                embeddings = model(imgs)
                loss, stats = batch_hard_loss(embeddings, labels, margin=config.MARGIN)
                val_loss += loss.item()
                val_accs.append(stats.get('triplet_accuracy', 0.0))
        val_loss = val_loss / max(1, len(val_loader))
        val_acc = float(sum(val_accs) / max(1, len(val_accs)))

        print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f} Val Acc: {val_acc*100:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            # Save best model
            torch.save(model.state_dict(), "best_model.pth")
            print("  New best model saved!")
        else:
            epochs_no_improve += 1
            print(f"  No improvement for {epochs_no_improve} epochs.")
            if epochs_no_improve >= config.EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered. Training stopped.")
                break

    print("Training complete.")
    
    # Reload best model for evaluation
    model.load_state_dict(torch.load("best_model.pth"))
    
    # 5. Evaluate on Validation Set
    print("\n--- Evaluation on Validation Set ---")
    val_loss_final = validate(model, val_loader, criterion, device)
    print(f"Final Validation Loss: {val_loss_final:.4f}")

    # Generate embeddings to check clustering quality (Optional but recommended)
    # We can just take a batch and see distances
    model.eval()
    with torch.no_grad():
        anchor, positive, negative = next(iter(val_loader))
        anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
        
        anchor_emb = model(anchor)
        positive_emb = model(positive)
        negative_emb = model(negative)
        
        pos_dist = torch.norm(anchor_emb - positive_emb, dim=1)
        neg_dist = torch.norm(anchor_emb - negative_emb, dim=1)
        
        print("\nSample distances from one batch:")
        print(f"Mean Positive Distance: {pos_dist.mean().item():.4f}")
        print(f"Mean Negative Distance: {neg_dist.mean().item():.4f}")
        
        # Accuracy: percentage of triplets where d(a,p) < d(a,n)
        accuracy = (pos_dist < neg_dist).float().mean().item()
        print(f"Triplet Accuracy (on this batch): {accuracy * 100:.2f}%")

if __name__ == "__main__":
    main()
