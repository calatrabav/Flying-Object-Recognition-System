## Flying Object Recognition (Triplet-YOLO & k-NN)

This project develops a system for identifying flying objects, specifically focusing on the **"aeroplane"** class, by integrating distance-metric learning via a modified CNN with optimized classification using k-NN.

***

## Project Aim

The objective is :

1.  To implement a **YOLO-based CNN** trained with **Triplet Loss** for robust, distance-metric-aware feature embedding.
2.  To achieve maximal recognition accuracy using a **k-Nearest Neighbors (k-NN)** classifier, optimized through **K-Fold Cross-Validation** on the resulting feature space.

***

## 🛠️ Methodology Overview

The system operates in three sequential phases:

### 1. Preprocessing and Normalization

* **PASCAL VOC Parsing:** Extracts ground truth **bounding box** and **class label** data from XML annotations.
* **OpenCV Integration:** Utilizes **OpenCV** (`preprocessing.py`) to isolate the object, apply **scale normalization** (e.g., resizing to $128 \times 128$ pixels), and refine the crop using available segmentation masks.

### 2. Feature Embedding (Metric Learning)

* **Architecture (`model_cnn.py`):** A modified **YOLO-based CNN** backbone is used as a feature extractor. The final layer outputs a fixed-dimensional **embedding vector** (e.g., 128-D).
* **Training (`train_triplet.py`):** The network is trained using **Triplet Loss**. This loss minimizes the distance between an **Anchor** and a **Positive** sample while maximizing the distance from a **Negative** sample by a margin $m$. 
* **Output:** Generates high-dimensional **feature embeddings** for the entire dataset (`feature_extractor.py`).

### 3. Classification and Optimization

* **k-NN Classification:** The feature embeddings and labels are used to train a k-NN model.
* **Optimization (`knn_tuning.py`):** The optimal number of neighbors ($k$) and distance metrics are determined using **$K$-Fold Cross-Validation** on the feature space to maximize recognition accuracy.

***

## 📚 Dataset

| Dataset | PASCAL VOC 2012 |
| :--- | :--- |
| **Use Case** | Object detection, classification, and segmentation benchmark. |
| **Relevance** | Provides the **"aeroplane"** class for flying object recognition, alongside high-quality **bounding box** and **segmentation** annotations critical for preprocessing. |
| **Data Usage** | Training the Triplet-YOLO feature extractor on all classes for generalized feature learning, then focusing k-NN training and testing on the extracted "aeroplane" features. |