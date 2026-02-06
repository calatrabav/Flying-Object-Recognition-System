import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from model_cnn import get_model
from preprocessing import get_training_data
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

def objective(trial):
    """
    Optuna objective function for tuning the CNN model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Sample hyperparameters
    dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.5)
    fc1_size = trial.suggest_int("fc1_size", 128, 1024, step=128)
    
    # Sample filter configuration strategies
    num_layers = trial.suggest_int("num_layers", 3, 5)
    base_filters = trial.suggest_categorical("base_filters", [16, 32, 64])
    
    num_filters_list = [base_filters * (2 ** i) for i in range(num_layers)]
    
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    margin = trial.suggest_float("margin", 0.2, 1.0) # Margin for Triplet Loss
    
    # 2. Build model with sampled parameters
    model = get_model(
        dropout_rate=dropout_rate,
        num_filters_list=num_filters_list,
        fc1_size=fc1_size
    ).to(device)
    
    # 3. Setup Data
    # train_subset, val_subset = get_training_data()
    # To save time during tuning, we can use a smaller subset of the data
    full_train, full_val = get_training_data()
    
    # Use 10% of the data for tuning
    train_subset_size = int(0.1 * len(full_train))
    val_subset_size = int(0.1 * len(full_val))
    
    train_subset, _ = random_split(full_train, [train_subset_size, len(full_train) - train_subset_size])
    val_subset, _ = random_split(full_val, [val_subset_size, len(full_val) - val_subset_size])
    
    # Create DataLoaders with triplets
    # Note: generating triplets every trial might be different, but okay for tuning
    train_loader = prepare_triplet_loader(train_subset, batch_size=32)
    val_loader = prepare_triplet_loader(val_subset, batch_size=32)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.TripletMarginLoss(margin=margin, p=2)
    
    # 4. Training Loop (Short run for tuning)
    num_epochs = 3 # Keep it small for tuning speed
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        # Report intermediate result
        trial.report(val_loss, epoch)
        
        # Pruning
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            
    return best_val_loss

if __name__ == "__main__":
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=10) 

    print("Best trial:")
    trial = study.best_trial

    print("  Value: ", trial.value)
    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))
