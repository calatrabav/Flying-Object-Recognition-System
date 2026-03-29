"""
Single Image Inference Script
Classifies a single image using the trained Flying Object Recognition system
Can be used for real-world testing and deployment
"""

import torch
import numpy as np
import pickle
import os
import sys
import argparse
from PIL import Image
import torchvision.transforms as transforms

from model_cnn import get_model
import config


class FlyingObjectClassifier:
    """Single image inference using trained model and k-NN classifier."""
    
    def __init__(self, model_path="best_model.pth", knn_path="./models/knn_final.pkl", device=None):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to trained CNN model
            knn_path: Path to trained k-NN model
            device: torch device (cuda/cpu), auto-detected if None
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Load CNN feature extractor
        print("Loading CNN feature extractor...")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = get_model(
            dropout_rate=config.DROPOUT_RATE,
            num_filters_list=config.NUM_FILTERS_LIST,
            fc1_size=config.FC1_SIZE
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"CNN model loaded from {model_path}")
        
        # Load k-NN classifier
        print("Loading k-NN classifier...")
        if not os.path.exists(knn_path):
            raise FileNotFoundError(f"k-NN model not found: {knn_path}")
        
        with open(knn_path, 'rb') as f:
            self.knn = pickle.load(f)
        print(f"k-NN model loaded from {knn_path}")
        print(f"  k={self.knn.n_neighbors}, metric={self.knn.metric}")
        
        # Setup preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Class names mapping (alphabetical order from PASCAL VOC)
        self.class_names = [
            'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
            'bus', 'car', 'cat', 'chair', 'cow',
            'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
    
    def preprocess_image(self, image_path):
        """
        Load and preprocess an image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            torch.Tensor of shape (1, 3, 128, 128)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0)  # Add batch dimension
        
        return img_tensor, img
    
    def extract_embedding(self, image_tensor):
        """
        Extract embedding from image.
        
        Args:
            image_tensor: torch.Tensor of shape (1, 3, 128, 128)
        
        Returns:
            numpy array of shape (1, 128)
        """
        image_tensor = image_tensor.to(self.device)
        
        with torch.no_grad():
            embedding = self.model(image_tensor)
        
        return embedding.cpu().numpy()
    
    def predict(self, embedding):
        """
        Predict class and confidence for an embedding.
        
        Args:
            embedding: numpy array of shape (1, 128)
        
        Returns:
            dict with prediction results
        """
        # Get k nearest neighbors
        distances, indices = self.knn.kneighbors(embedding)
        
        # Get predicted class
        predicted_class_id = self.knn.predict(embedding)[0]
        predicted_class_name = self.class_names[predicted_class_id]
        
        # Get neighbor predictions and distances
        neighbor_classes = self.knn._y[indices[0]]
        neighbor_distances = distances[0]
        
        # Calculate confidence (% of neighbors voting for predicted class)
        confidence = np.sum(neighbor_classes == predicted_class_id) / self.knn.n_neighbors
        
        # Calculate probability scores for all classes
        class_votes = np.zeros(len(self.class_names))
        for neighbor_class in neighbor_classes:
            class_votes[neighbor_class] += 1
        class_probabilities = class_votes / self.knn.n_neighbors
        
        # Top-k predictions
        top_k_indices = np.argsort(class_probabilities)[::-1][:3]
        
        result = {
            'predicted_class': predicted_class_name,
            'predicted_class_id': predicted_class_id,
            'confidence': float(confidence),
            'avg_distance_to_neighbors': float(np.mean(neighbor_distances)),
            'top_k_predictions': [
                {
                    'class': self.class_names[idx],
                    'probability': float(class_probabilities[idx])
                }
                for idx in top_k_indices if class_probabilities[idx] > 0
            ],
            'neighbors': [
                {
                    'class': self.class_names[neighbor_classes[i]],
                    'distance': float(neighbor_distances[i])
                }
                for i in range(len(neighbor_classes))
            ]
        }
        
        return result
    
    def classify_image(self, image_path):
        """
        End-to-end classification of an image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            dict with classification results
        """
        # Preprocess
        img_tensor, pil_image = self.preprocess_image(image_path)
        
        # Extract embedding
        embedding = self.extract_embedding(img_tensor)
        
        # Predict
        result = self.predict(embedding)
        
        return result, pil_image


def format_results(result):
    """Format and print results nicely."""
    print("\n" + "="*70)
    print("CLASSIFICATION RESULT")
    print("="*70)
    
    print(f"\nPredicted Class: {result['predicted_class'].upper()}")
    print(f"Confidence:     {result['confidence']*100:.2f}%")
    print(f"Avg Neighbor Distance: {result['avg_distance_to_neighbors']:.4f}")
    
    print("\nTop 3 Predictions:")
    for i, pred in enumerate(result['top_k_predictions'], 1):
        print(f"  {i}. {pred['class']:15s} - {pred['probability']*100:6.2f}%")
    
    print("\nK-NN Neighbors:")
    print(f"  {'Class':15s} {'Distance':>10s}")
    print("  " + "-"*25)
    for neighbor in result['neighbors']:
        print(f"  {neighbor['class']:15s} {neighbor['distance']:>10.4f}")
    
    print("="*70)


def main():
    """Main inference script."""
    parser = argparse.ArgumentParser(description="Classify flying object in an image")
    parser.add_argument('image_path', help='Path to image file')
    parser.add_argument('--model', default='best_model.pth', help='Path to CNN model')
    parser.add_argument('--knn', default='./models/knn_final.pkl', help='Path to k-NN model')
    parser.add_argument('--save-result', action='store_true', help='Save result with visualization')
    
    args = parser.parse_args()
    
    # Initialize classifier
    try:
        classifier = FlyingObjectClassifier(args.model, args.knn)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
    
    # Classify image
    print(f"\nClassifying image: {args.image_path}")
    try:
        result, pil_image = classifier.classify_image(args.image_path)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return
    
    # Display results
    format_results(result)
    
    # Save result with visualization if requested
    if args.save_result:
        os.makedirs('./inference_results', exist_ok=True)
        
        # Save image with prediction
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(pil_image)
        ax.axis('off')
        
        title = f"{result['predicted_class'].upper()}\n"
        title += f"Confidence: {result['confidence']*100:.2f}%"
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        filename = os.path.join('./inference_results', 
                               f"result_{result['predicted_class']}.png")
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"\nResult saved to {filename}")
        plt.close()


if __name__ == "__main__":
    main()
