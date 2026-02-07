import torch
import torch.nn as nn
import torch.optim as optim
from preprocessing import get_training_data
from model_cnn import get_model
from utils.triplet_loader import prepare_triplet_loader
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
    print(f"Using device: {device}")

    # 1. Load Data
    print("Loading data...")
    train_subset, val_subset = get_training_data()
    
    train_loader = prepare_triplet_loader(train_subset, batch_size=config.BATCH_SIZE)
    val_loader = prepare_triplet_loader(val_subset, batch_size=config.BATCH_SIZE)
    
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
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f}")
        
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

if __name__ == "__main__":
    main()
