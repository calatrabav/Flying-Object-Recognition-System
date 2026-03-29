
"""
Comprehensive Evaluation Script
Evaluates the Flying Object Recognition system on train/val/test splits
Shows detailed metrics and visualizations
"""

import torch
import numpy as np
import pickle
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from model_cnn import get_model
from feature_extractor import load_embeddings
from preprocessing import get_training_data
from torch.utils.data import DataLoader, ConcatDataset
import config


def evaluate_on_split(knn_model, embeddings, labels, split_name="Test"):
    """Evaluate k-NN model on a dataset split."""
    y_pred = knn_model.predict(embeddings)
    
    accuracy = accuracy_score(labels, y_pred)
    precision = precision_score(labels, y_pred, average='weighted', zero_division=0)
    recall = recall_score(labels, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(labels, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{split_name} Set Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'y_pred': y_pred,
        'y_true': labels,
        'confusion_matrix': confusion_matrix(labels, y_pred)
    }


def plot_confusion_matrix(y_true, y_pred, class_names, split_name=""):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {split_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Save figure
    os.makedirs('./results', exist_ok=True)
    filename = f'./results/confusion_matrix_{split_name.lower().replace(" ", "_")}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to {filename}")
    plt.close()


def get_class_names(labels):
    """Get class names from labels."""
    unique_labels = np.unique(labels)
    # Create mapping from numerical labels to class names
    class_names = {i: f'Class_{i}' for i in unique_labels}
    return class_names


def evaluate_binary_classification(knn_model, embeddings, labels, target_class=0):
    """
    Evaluate detection of a specific class (e.g., aeroplane) vs all others.
    
    Args:
        knn_model: Trained k-NN classifier
        embeddings: Feature vectors
        labels: True class labels
        target_class: Class ID to detect (0 for aeroplane if it's first in alphabetical order)
    """
    print("\n" + "="*70)
    print("Binary Classification Evaluation (Aeroplane vs Rest)")
    print("="*70)
    
    # Convert to binary labels
    binary_labels = (labels == target_class).astype(int)
    binary_preds = (knn_model.predict(embeddings) == target_class).astype(int)
    
    # Get predictions and distances from k-NN
    distances, indices = knn_model.kneighbors(embeddings)
    
    # Compute confidence based on neighbor predictions
    neighbor_predictions = knn_model._fit_X[indices]  # Get neighbors' labels
    confidence = np.sum(neighbor_predictions == target_class, axis=1) / knn_model.n_neighbors
    
    accuracy = accuracy_score(binary_labels, binary_preds)
    precision = precision_score(binary_labels, binary_preds, zero_division=0)
    recall = recall_score(binary_labels, binary_preds, zero_division=0)
    f1 = f1_score(binary_labels, binary_preds, zero_division=0)
    
    # Calculate true positives, false positives, etc.
    tp = np.sum((binary_preds == 1) & (binary_labels == 1))
    tn = np.sum((binary_preds == 0) & (binary_labels == 0))
    fp = np.sum((binary_preds == 1) & (binary_labels == 0))
    fn = np.sum((binary_preds == 0) & (binary_labels == 1))
    
    print(f"\nBinary Classification Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Positives:  {tp}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'confidence': confidence
    }


def main():
    """Main evaluation pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load embeddings and k-NN model
    print("\n" + "="*70)
    print("Loading Pre-trained Components")
    print("="*70)
    
    print("Loading embeddings...")
    try:
        embeddings, labels = load_embeddings(output_dir="./embeddings")
    except FileNotFoundError:
        print("ERROR: Embeddings not found! Run feature_extractor.py first.")
        return
    
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Unique classes: {np.unique(labels)}")
    print(f"Class distribution: {np.bincount(labels)}")
    
    print("\nLoading k-NN model...")
    try:
        with open("./models/knn_final.pkl", 'rb') as f:
            knn_model = pickle.load(f)
        print(f"k-NN model loaded (k={knn_model.n_neighbors}, metric={knn_model.metric})")
    except FileNotFoundError:
        print("ERROR: k-NN model not found! Run knn_tuning.py first.")
        return
    
    # 2. Load original train/val split for proper evaluation
    print("\nLoading original data splits...")
    train_dataset, val_dataset = get_training_data(val_split=0.2)
    
    # Get labels for train and val sets
    def get_labels_from_dataset(dataset):
        labels_list = []
        for _, label in dataset:
            labels_list.append(label)
        return np.array(labels_list)
    
    train_labels = get_labels_from_dataset(train_dataset)
    val_labels = get_labels_from_dataset(val_dataset)
    
    # Get corresponding indices and embeddings
    train_indices = train_dataset.indices
    val_indices = val_dataset.indices
    
    train_embeddings = embeddings[train_indices]
    val_embeddings = embeddings[val_indices]
    
    print(f"Train set size: {len(train_embeddings)}")
    print(f"Validation set size: {len(val_embeddings)}")
    
    # 3. Evaluate on each split
    print("\n" + "="*70)
    print("Multi-Split Evaluation")
    print("="*70)
    
    results = {}
    
    # Train evaluation
    results['train'] = evaluate_on_split(knn_model, train_embeddings, train_labels, "Train")
    
    # Validation evaluation
    results['val'] = evaluate_on_split(knn_model, val_embeddings, val_labels, "Validation")
    
    # Full dataset evaluation
    results['full'] = evaluate_on_split(knn_model, embeddings, labels, "Full Dataset")
    
    # 4. Binary classification evaluation (aeroplane detection)
    binary_results = evaluate_binary_classification(knn_model, embeddings, labels, target_class=0)
    results['binary'] = binary_results
    
    # 5. Detailed classification report
    print("\n" + "="*70)
    print("Detailed Classification Report (Full Dataset)")
    print("="*70)
    y_pred = knn_model.predict(embeddings)
    print(classification_report(labels, y_pred, zero_division=0))
    
    # 6. Visualizations
    print("\n" + "="*70)
    print("Generating Visualizations")
    print("="*70)
    
    class_names = get_class_names(labels)
    class_name_list = [class_names[i] for i in sorted(np.unique(labels))]
    
    # Confusion matrices
    plot_confusion_matrix(results['train']['y_true'], results['train']['y_pred'], 
                         class_name_list, "Train")
    plot_confusion_matrix(results['val']['y_true'], results['val']['y_pred'], 
                         class_name_list, "Validation")
    plot_confusion_matrix(results['full']['y_true'], results['full']['y_pred'], 
                         class_name_list, "Full Dataset")
    
    # Metrics comparison
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    splits = ['train', 'val', 'full']
    
    for idx, metric in enumerate(metrics):
        values = [results[split][metric] for split in splits]
        axes[idx].bar(splits, values, color=['blue', 'orange', 'green'])
        axes[idx].set_ylabel(metric.capitalize())
        axes[idx].set_ylim([0, 1])
        axes[idx].set_title(f'{metric.capitalize()} Comparison')
        
        for i, v in enumerate(values):
            axes[idx].text(i, v + 0.02, f'{v:.4f}', ha='center')
    
    plt.tight_layout()
    os.makedirs('./results', exist_ok=True)
    plt.savefig('./results/metrics_comparison.png', dpi=150, bbox_inches='tight')
    print("Metrics comparison saved to ./results/metrics_comparison.png")
    plt.close()
    
    # Summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"\nTrain Accuracy: {results['train']['accuracy']:.4f}")
    print(f"Validation Accuracy: {results['val']['accuracy']:.4f}")
    print(f"Full Dataset Accuracy: {results['full']['accuracy']:.4f}")
    print(f"\nBinary (Aeroplane) F1-Score: {results['binary']['f1']:.4f}")
    print(f"Binary (Aeroplane) Precision: {results['binary']['precision']:.4f}")
    print(f"Binary (Aeroplane) Recall: {results['binary']['recall']:.4f}")
    print("="*70)
    
    # Save results
    results_summary = {
        'train': results['train'],
        'val': results['val'],
        'full': results['full'],
        'binary': results['binary'],
        'k': knn_model.n_neighbors,
        'metric': knn_model.metric,
    }
    
    with open('./results/evaluation_summary.pkl', 'wb') as f:
        pickle.dump(results_summary, f)
    
    print("\nEvaluation results saved to ./results/evaluation_summary.pkl")


if __name__ == "__main__":
    main()
