"""
k-NN Classification with k-Fold Cross-Validation
Tunes the number of neighbors (k) and distance metric for optimal classification accuracy
"""

import numpy as np
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import os
from typing import Dict, List, Tuple
import warnings

from feature_extractor import load_embeddings

warnings.filterwarnings('ignore')


class KNNTuner:
    """Tunes k-NN hyperparameters using k-fold cross-validation."""
    
    def __init__(self, embeddings: np.ndarray, labels: np.ndarray, n_splits: int = 5, random_state: int = 42):
        """
        Args:
            embeddings: Feature vectors of shape (N, D)
            labels: Class labels of shape (N,)
            n_splits: Number of folds for cross-validation
            random_state: Random seed for reproducibility
        """
        self.embeddings = embeddings
        self.labels = labels
        self.n_splits = n_splits
        self.random_state = random_state
        self.kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        
        # Results storage
        self.results = {}
        self.best_params = None
        self.best_score = 0.0
    
    def tune(self, 
             k_values: List[int] = None, 
             metrics: List[str] = None) -> Dict:
        """
        Perform grid search with k-fold CV over k values and distance metrics.
        
        Args:
            k_values: List of k values to test (default: [3, 5, 7, 9, 11, 15])
            metrics: List of distance metrics (default: ['euclidean', 'cosine', 'manhattan'])
        
        Returns:
            Dictionary with results for each (k, metric) combination
        """
        if k_values is None:
            k_values = [3, 5, 7, 9, 11, 15]
        
        if metrics is None:
            metrics = ['euclidean', 'cosine', 'manhattan']
        
        print("="*70)
        print("k-NN Hyperparameter Tuning with k-Fold Cross-Validation")
        print("="*70)
        print(f"Number of samples: {len(self.embeddings)}")
        print(f"Embedding dimension: {self.embeddings.shape[1]}")
        print(f"Number of classes: {len(np.unique(self.labels))}")
        print(f"Number of CV folds: {self.n_splits}")
        print(f"Testing k values: {k_values}")
        print(f"Testing metrics: {metrics}")
        print("-"*70)
        
        fold_num = 0
        for train_idx, test_idx in self.kfold.split(self.embeddings):
            fold_num += 1
            X_train, X_test = self.embeddings[train_idx], self.embeddings[test_idx]
            y_train, y_test = self.labels[train_idx], self.labels[test_idx]
            
            print(f"\nFold {fold_num}/{self.n_splits}")
            print(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")
            
            for k in k_values:
                for metric in metrics:
                    key = (k, metric)
                    
                    # Initialize k-NN classifier
                    knn = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
                    knn.fit(X_train, y_train)
                    
                    # Predict on test fold
                    y_pred = knn.predict(X_test)
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_test, y_pred)
                    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                    
                    # Store results
                    if key not in self.results:
                        self.results[key] = {
                            'fold_accuracies': [],
                            'fold_f1_scores': [],
                            'fold_precisions': [],
                            'fold_recalls': [],
                        }
                    
                    self.results[key]['fold_accuracies'].append(accuracy)
                    self.results[key]['fold_f1_scores'].append(f1)
                    self.results[key]['fold_precisions'].append(precision)
                    self.results[key]['fold_recalls'].append(recall)
        
        # Compute mean scores across folds
        print("\n" + "="*70)
        print("Cross-Validation Results Summary")
        print("="*70)
        print(f"{'k':>4} {'Metric':>12} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
        print("-"*70)
        
        for k in k_values:
            for metric in metrics:
                key = (k, metric)
                
                mean_accuracy = np.mean(self.results[key]['fold_accuracies'])
                mean_precision = np.mean(self.results[key]['fold_precisions'])
                mean_recall = np.mean(self.results[key]['fold_recalls'])
                mean_f1 = np.mean(self.results[key]['fold_f1_scores'])
                
                # Update best parameters
                if mean_f1 > self.best_score:
                    self.best_score = mean_f1
                    self.best_params = (k, metric)
                
                print(f"{k:>4} {metric:>12} {mean_accuracy:>10.4f} {mean_precision:>10.4f} {mean_recall:>10.4f} {mean_f1:>10.4f}")
        
        print("="*70)
        if self.best_params:
            best_k, best_metric = self.best_params
            print(f"\nBest k-NN Configuration:")
            print(f"  k = {best_k}")
            print(f"  Metric = {best_metric}")
            print(f"  Mean F1-Score = {self.best_score:.4f}")
        print("="*70)
        
        return self.results
    
    def train_final_model(self):
        """Train final model with best hyperparameters on entire dataset."""
        if self.best_params is None:
            raise ValueError("Must run tune() before training final model")
        
        best_k, best_metric = self.best_params
        
        print(f"\nTraining final k-NN model with best parameters...")
        print(f"  k = {best_k}, metric = {best_metric}")
        
        knn = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric, n_jobs=-1)
        knn.fit(self.embeddings, self.labels)
        
        # Save the model
        output_dir = "./models"
        os.makedirs(output_dir, exist_ok=True)
        model_path = os.path.join(output_dir, "knn_final.pkl")
        
        with open(model_path, 'wb') as f:
            pickle.dump(knn, f)
        
        print(f"Model saved to {model_path}")
        
        return knn
    
    def get_summary(self) -> Dict:
        """Get summary of tuning results."""
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'all_results': self.results,
        }


def main():
    """Main k-NN tuning pipeline."""
    
    # 1. Load embeddings
    print("Loading embeddings...")
    try:
        embeddings, labels = load_embeddings(output_dir="./embeddings")
    except FileNotFoundError:
        print("ERROR: Embeddings not found!")
        print("Please run feature_extractor.py first to generate embeddings.")
        return
    
    print(f"Loaded embeddings shape: {embeddings.shape}")
    print(f"Loaded labels shape: {labels.shape}")
    
    # 2. Initialize tuner
    tuner = KNNTuner(embeddings, labels, n_splits=5, random_state=42)
    
    # 3. Perform hyperparameter tuning
    results = tuner.tune(
        k_values=[3, 5, 7, 9, 11, 15],
        metrics=['euclidean', 'cosine', 'manhattan']
    )
    
    # 4. Train final model with best parameters
    final_knn = tuner.train_final_model()
    
    # 5. Evaluate on full dataset (for reference)
    y_pred = final_knn.predict(embeddings)
    full_accuracy = accuracy_score(labels, y_pred)
    full_f1 = f1_score(labels, y_pred, average='weighted')
    
    print(f"\nFinal Model Performance on Full Dataset:")
    print(f"  Accuracy: {full_accuracy:.4f}")
    print(f"  F1-Score: {full_f1:.4f}")
    
    # 6. Save results summary
    summary = tuner.get_summary()
    summary['full_accuracy'] = full_accuracy
    summary['full_f1'] = full_f1
    
    output_dir = "./results"
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "knn_tuning_summary.pkl")
    
    with open(summary_path, 'wb') as f:
        pickle.dump(summary, f)
    
    print(f"\nResults summary saved to {summary_path}")


if __name__ == "__main__":
    main()
