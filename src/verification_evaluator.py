#!/usr/bin/env python3
"""
Face Verification Evaluator for GhostFaceNet
Evaluates trained models on face verification tasks using NPZ test data
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Add GhostFaceNets directory to Python path
sys.path.append('../GhostFaceNets')

from npz_data_loader import NPZFaceVerificationLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceVerificationEvaluator:
    """
    Evaluator for face verification using trained GhostFaceNet embeddings.
    """
    
    def __init__(self,
                 model_path: str,
                 data_dir: str = "dataset_compressed",
                 batch_size: int = 64):
        """
        Initialize the face verification evaluator.
        
        Args:
            model_path: Path to trained embedding model
            data_dir: Directory containing NPZ dataset
            batch_size: Batch size for evaluation
        """
        self.model_path = model_path
        self.data_dir = data_dir
        self.batch_size = batch_size
        
        # Load model
        self.model = None
        self.load_model()
        
        # Initialize data loader for verification pairs with compressed dataset preference
        self.data_loader = NPZFaceVerificationLoader(
            data_dir=f"../{data_dir}",
            batch_size=batch_size,
            quality_threshold=0.0,  # Use all samples for evaluation
            prefer_original=False  # Use compressed datasets by default
        )
        
        logger.info(f"Initialized face verification evaluator")
    
    def load_model(self) -> None:
        """Load the trained embedding model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        logger.info(f"Loading model from: {self.model_path}")
        
        try:
            self.model = keras.models.load_model(self.model_path, compile=False)
            logger.info(f"Model loaded successfully: {self.model.count_params():,} parameters")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def extract_embeddings(self, images: np.ndarray) -> np.ndarray:
        """
        Extract embeddings from face images.
        
        Args:
            images: Face images array (N, H, W, C)
            
        Returns:
            Embeddings array (N, embedding_dim)
        """
        # Ensure images are normalized
        if images.max() > 1.0:
            images = images.astype(np.float32) / 255.0
        else:
            images = images.astype(np.float32)
        
        # Extract embeddings
        embeddings = self.model.predict(images, batch_size=self.batch_size, verbose=0)
        
        # Normalize embeddings (L2 normalization)
        embeddings = tf.nn.l2_normalize(embeddings, axis=1)
        
        return embeddings.numpy()
    
    def compute_cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between embedding pairs.
        
        Args:
            emb1: First embeddings (N, D)
            emb2: Second embeddings (N, D)
            
        Returns:
            Cosine similarities (N,)
        """
        # Embeddings are already L2 normalized, so dot product = cosine similarity
        similarities = np.sum(emb1 * emb2, axis=1)
        return similarities
    
    def evaluate_verification_pairs(self, split_name: str = "test") -> Dict[str, float]:
        """
        Evaluate face verification on NPZ pairs data.
        
        Args:
            split_name: Data split to evaluate ("train", "val", "test")
            
        Returns:
            Evaluation metrics dictionary
        """
        logger.info(f"Evaluating face verification on {split_name} set...")
        
        # Load NPZ data
        self.data_loader.load_npz_data()
        
        if split_name == "test":
            split_data = self.data_loader.test_data
        elif split_name == "val":
            split_data = self.data_loader.val_data
        elif split_name == "train":
            split_data = self.data_loader.train_data
        else:
            raise ValueError(f"Unknown split: {split_name}")
        
        # Extract data
        images1 = split_data['images1']
        images2 = split_data['images2']
        labels = split_data['labels']  # 1 for same person, 0 for different
        
        logger.info(f"Processing {len(images1)} verification pairs...")
        
        # Extract embeddings for both image sets
        logger.info("Extracting embeddings for first images...")
        embeddings1 = self.extract_embeddings(images1)
        
        logger.info("Extracting embeddings for second images...")
        embeddings2 = self.extract_embeddings(images2)
        
        # Compute similarities
        logger.info("Computing cosine similarities...")
        similarities = self.compute_cosine_similarity(embeddings1, embeddings2)
        
        # Compute metrics
        metrics = self.compute_verification_metrics(similarities, labels)
        
        logger.info(f"Verification evaluation completed on {split_name} set")
        return metrics
    
    def compute_verification_metrics(self, 
                                   similarities: np.ndarray, 
                                   labels: np.ndarray) -> Dict[str, float]:
        """
        Compute face verification metrics.
        
        Args:
            similarities: Cosine similarities between pairs
            labels: Ground truth labels (1=same, 0=different)
            
        Returns:
            Dictionary containing verification metrics
        """
        # Compute ROC curve
        fpr, tpr, thresholds = roc_curve(labels, similarities)
        roc_auc = auc(fpr, tpr)
        
        # Find optimal threshold (point closest to (0,1))
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        
        # Compute accuracy at optimal threshold
        predictions = (similarities >= optimal_threshold).astype(int)
        accuracy = np.mean(predictions == labels)
        
        # Compute Equal Error Rate (EER)
        fnr = 1 - tpr
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        
        # Compute accuracy at different thresholds
        thresholds_to_test = [0.3, 0.4, 0.5, 0.6, 0.7]
        threshold_accuracies = {}
        
        for thresh in thresholds_to_test:
            preds = (similarities >= thresh).astype(int)
            acc = np.mean(preds == labels)
            threshold_accuracies[f'acc_at_{thresh}'] = acc
        
        metrics = {
            'auc': roc_auc,
            'accuracy': accuracy,
            'optimal_threshold': optimal_threshold,
            'eer': eer,
            'num_pairs': len(labels),
            'num_positive': np.sum(labels),
            'num_negative': len(labels) - np.sum(labels),
            **threshold_accuracies
        }
        
        # Log metrics
        logger.info("Verification Metrics:")
        logger.info(f"  AUC: {metrics['auc']:.4f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  EER: {metrics['eer']:.4f}")
        logger.info(f"  Optimal threshold: {metrics['optimal_threshold']:.3f}")
        logger.info(f"  Positive pairs: {metrics['num_positive']}")
        logger.info(f"  Negative pairs: {metrics['num_negative']}")
        
        return metrics
    
    def plot_roc_curve(self, 
                      similarities: np.ndarray, 
                      labels: np.ndarray,
                      save_path: str = "plots/roc_curve.png") -> None:
        """
        Plot ROC curve for face verification.
        
        Args:
            similarities: Cosine similarities
            labels: Ground truth labels
            save_path: Path to save plot
        """
        # Create plots directory
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Compute ROC curve
        fpr, tpr, thresholds = roc_curve(labels, similarities)
        roc_auc = auc(fpr, tpr)
        
        # Plot
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Face Verification ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"ROC curve saved to: {save_path}")
    
    def plot_similarity_distribution(self, 
                                   similarities: np.ndarray,
                                   labels: np.ndarray,
                                   save_path: str = "plots/similarity_distribution.png") -> None:
        """
        Plot similarity score distributions for positive and negative pairs.
        
        Args:
            similarities: Cosine similarities
            labels: Ground truth labels  
            save_path: Path to save plot
        """
        # Create plots directory
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Separate positive and negative pairs
        positive_sims = similarities[labels == 1]
        negative_sims = similarities[labels == 0]
        
        # Plot
        plt.figure(figsize=(10, 6))
        
        plt.hist(negative_sims, bins=50, alpha=0.7, color='red', 
                label=f'Different persons ({len(negative_sims)} pairs)', density=True)
        plt.hist(positive_sims, bins=50, alpha=0.7, color='blue', 
                label=f'Same person ({len(positive_sims)} pairs)', density=True)
        
        plt.xlabel('Cosine Similarity')
        plt.ylabel('Density')
        plt.title('Face Verification Similarity Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        plt.axvline(np.mean(positive_sims), color='blue', linestyle='--', alpha=0.8,
                   label=f'Same person mean: {np.mean(positive_sims):.3f}')
        plt.axvline(np.mean(negative_sims), color='red', linestyle='--', alpha=0.8,
                   label=f'Different persons mean: {np.mean(negative_sims):.3f}')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Similarity distribution plot saved to: {save_path}")
    
    def comprehensive_evaluation(self, 
                               splits: List[str] = ["test"],
                               save_plots: bool = True) -> Dict[str, Dict[str, float]]:
        """
        Run comprehensive face verification evaluation.
        
        Args:
            splits: Data splits to evaluate
            save_plots: Whether to save evaluation plots
            
        Returns:
            Evaluation results for each split
        """
        logger.info("Starting comprehensive face verification evaluation...")
        
        all_results = {}
        
        for split in splits:
            logger.info(f"\n{'='*50}")
            logger.info(f"Evaluating {split.upper()} split")
            logger.info(f"{'='*50}")
            
            # Evaluate verification pairs
            results = self.evaluate_verification_pairs(split)
            all_results[split] = results
            
            if save_plots:
                # Load data for plotting
                self.data_loader.load_npz_data()
                
                if split == "test":
                    split_data = self.data_loader.test_data
                elif split == "val":
                    split_data = self.data_loader.val_data
                elif split == "train":
                    split_data = self.data_loader.train_data
                
                images1 = split_data['images1']
                images2 = split_data['images2']
                labels = split_data['labels']
                
                # Extract embeddings and compute similarities
                embeddings1 = self.extract_embeddings(images1)
                embeddings2 = self.extract_embeddings(images2)
                similarities = self.compute_cosine_similarity(embeddings1, embeddings2)
                
                # Save plots
                self.plot_roc_curve(similarities, labels, f"plots/{split}_roc_curve.png")
                self.plot_similarity_distribution(similarities, labels, f"plots/{split}_similarity_dist.png")
        
        logger.info(f"\n{'='*50}")
        logger.info("COMPREHENSIVE EVALUATION SUMMARY")
        logger.info(f"{'='*50}")
        
        for split, results in all_results.items():
            logger.info(f"{split.upper()} Split Results:")
            logger.info(f"  AUC: {results['auc']:.4f}")
            logger.info(f"  Accuracy: {results['accuracy']:.4f}")
            logger.info(f"  EER: {results['eer']:.4f}")
        
        return all_results


def main():
    """Main evaluation function."""
    logger.info("Starting GhostFaceNet face verification evaluation...")
    
    # Configuration - defaults to compressed datasets
    model_path = "models/ghostface_lfw_embedding.h5"
    data_dir = "dataset_compressed"
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found: {model_path}")
        logger.info("Please train the model first using ghostface_train.py")
        return False
    
    try:
        # Initialize evaluator
        evaluator = FaceVerificationEvaluator(
            model_path=model_path,
            data_dir=data_dir,
            batch_size=64
        )
        
        # Run comprehensive evaluation
        results = evaluator.comprehensive_evaluation(
            splits=["test", "val"],
            save_plots=True
        )
        
        logger.info("✅ Face verification evaluation completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Evaluation failed: {str(e)}")
        return False


if __name__ == "__main__":
    success = main()