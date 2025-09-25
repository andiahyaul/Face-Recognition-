#!/usr/bin/env python3
"""
GhostFaceNet Training Script for NPZ Face Verification Data
Integrates custom NPZ data loader with GhostFaceNet training pipeline
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import logging
from typing import Dict, Any, List, Tuple

# Add GhostFaceNets directory to Python path
sys.path.append('../GhostFaceNets')

# Import GhostFaceNet modules
import GhostFaceNets
import losses
# import myCallbacks  # Skip due to tkinter dependency
# import evals        # Skip for now
from npz_data_loader import NPZFaceVerificationLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configure TensorFlow GPU
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
logger.info(f"Available GPUs: {len(gpus)}")

class GhostFaceNetTrainer:
    """
    GhostFaceNet trainer adapted for NPZ face verification data.
    """
    
    def __init__(self,
                 data_dir: str = "dataset_compressed",
                 model_save_path: str = "models/ghostface_model.h5",
                 batch_size: int = 64,
                 emb_dim: int = 512,
                 quality_threshold: float = 0.5,
                 model_width: float = 1.3,
                 model_version: str = "ghostnetv1"):
        """
        Initialize the GhostFaceNet trainer.
        
        Args:
            data_dir: Directory containing NPZ dataset files
            model_save_path: Path to save trained model
            batch_size: Training batch size
            emb_dim: Embedding dimension
            quality_threshold: Minimum quality score for samples
            model_width: GhostNet width multiplier
            model_version: Model version ('ghostnetv1' or 'ghostnetv2')
        """
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.batch_size = batch_size
        self.emb_dim = emb_dim
        self.quality_threshold = quality_threshold
        self.model_width = model_width
        self.model_version = model_version
        
        # Create model save directory
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        
        # Initialize data loader with compressed dataset preference
        self.data_loader = NPZFaceVerificationLoader(
            data_dir=f"../{data_dir}",
            batch_size=batch_size,
            quality_threshold=quality_threshold,
            prefer_original=False  # Use compressed datasets by default
        )
        
        # Model components
        self.basic_model = None
        self.model = None
        self.datasets = None
        
        logger.info(f"Initialized GhostFaceNet trainer with batch_size={batch_size}, emb_dim={emb_dim}")
    
    def prepare_data(self) -> None:
        """Prepare training, validation and test datasets."""
        logger.info("Preparing datasets...")
        self.datasets = self.data_loader.prepare_datasets()
        self.dataset_info = self.data_loader.get_dataset_info()
        
        logger.info("Dataset preparation complete:")
        for key, value in self.dataset_info.items():
            logger.info(f"  {key}: {value}")
    
    def build_model(self) -> None:
        """Build GhostFaceNet model with ArcFace loss."""
        logger.info(f"Building {self.model_version} model...")
        
        # Build basic model (backbone)
        if self.model_version.lower() == "ghostnetv1":
            self.basic_model = GhostFaceNets.buildin_models(
                stem_model="ghostnetv1",
                dropout=0,
                emb_shape=self.emb_dim,
                input_shape=(112, 112, 3),
                output_layer="GDC",
                bn_momentum=0.99,
                bn_epsilon=0.001,
            )
        else:
            self.basic_model = GhostFaceNets.buildin_models(
                stem_model="ghostnetv2", 
                dropout=0,
                emb_shape=self.emb_dim,
                input_shape=(112, 112, 3),
                output_layer="GDC",
                bn_momentum=0.99,
                bn_epsilon=0.001,
            )
        
        if self.basic_model is None:
            raise ValueError(f"Failed to build {self.model_version} model")
        
        # Add ArcFace classification layer
        num_classes = self.dataset_info['num_identities']
        logger.info(f"Adding ArcFace layer with {num_classes} classes")
        
        # Create model with ArcFace loss
        embedding_layer = self.basic_model.output
        arcface_layer = losses.ArcfaceLoss(num_classes=num_classes, scale=32.0)(embedding_layer)
        
        self.model = keras.models.Model(self.basic_model.input, arcface_layer)
        
        logger.info(f"Model built successfully:")
        logger.info(f"  Architecture: {self.model_version}")
        logger.info(f"  Embedding dim: {self.emb_dim}")
        logger.info(f"  Output classes: {num_classes}")
        logger.info(f"  Total parameters: {self.model.count_params():,}")
    
    def compile_model(self, 
                     learning_rate: float = 0.001,
                     optimizer_name: str = "adam") -> None:
        """
        Compile the model with optimizer and loss.
        
        Args:
            learning_rate: Initial learning rate
            optimizer_name: Optimizer type ('adam', 'sgd', 'adamw')
        """
        logger.info(f"Compiling model with {optimizer_name} optimizer, lr={learning_rate}")
        
        # Choose optimizer
        if optimizer_name.lower() == "adam":
            optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name.lower() == "sgd":
            optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9, nesterov=True)
        elif optimizer_name.lower() == "adamw":
            optimizer = keras.optimizers.AdamW(learning_rate=learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        
        # Compile model
        self.model.compile(
            optimizer=optimizer,
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
        )
        
        logger.info("Model compilation complete")
    
    def create_callbacks(self) -> List[keras.callbacks.Callback]:
        """Create training callbacks."""
        callbacks = []
        
        # Model checkpoint
        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=self.model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            mode='max',
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        
        # Learning rate reduction
        lr_callback = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(lr_callback)
        
        # Early stopping
        early_stop_callback = keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop_callback)
        
        # TensorBoard logging
        tensorboard_callback = keras.callbacks.TensorBoard(
            log_dir='logs/ghostface_training',
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard_callback)
        
        logger.info(f"Created {len(callbacks)} training callbacks")
        return callbacks
    
    def train(self, 
             epochs: int = 50,
             learning_rate: float = 0.001,
             optimizer: str = "adam",
             progressive_training: bool = True) -> keras.callbacks.History:
        """
        Train the GhostFaceNet model.
        
        Args:
            epochs: Number of training epochs
            learning_rate: Initial learning rate  
            optimizer: Optimizer type
            progressive_training: Whether to use progressive ArcFace scaling
            
        Returns:
            Training history
        """
        if self.datasets is None:
            self.prepare_data()
        
        if self.model is None:
            self.build_model()
        
        # Initial compilation
        self.compile_model(learning_rate, optimizer)
        
        # Get datasets
        train_ds, val_ds, test_ds = self.datasets
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        logger.info("Starting training...")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Batch size: {self.batch_size}")
        logger.info(f"  Learning rate: {learning_rate}")
        logger.info(f"  Progressive training: {progressive_training}")
        
        if progressive_training:
            # Progressive training with different ArcFace scales
            history_parts = []
            
            # Phase 1: Lower scale (epochs 1-20)
            logger.info("Phase 1: Training with ArcFace scale=32")
            self._update_arcface_scale(32.0)
            history1 = self.model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=min(20, epochs),
                callbacks=callbacks,
                verbose=1
            )
            history_parts.append(history1)
            
            if epochs > 20:
                # Phase 2: Higher scale (epochs 21-end)
                logger.info("Phase 2: Training with ArcFace scale=64")
                self._update_arcface_scale(64.0)
                # Reduce learning rate for second phase
                new_lr = learning_rate * 0.1
                self.model.optimizer.learning_rate.assign(new_lr)
                
                history2 = self.model.fit(
                    train_ds,
                    validation_data=val_ds,
                    epochs=epochs,
                    initial_epoch=20,
                    callbacks=callbacks,
                    verbose=1
                )
                history_parts.append(history2)
            
            # Combine histories
            history = self._combine_histories(history_parts)
            
        else:
            # Standard training
            history = self.model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=callbacks,
                verbose=1
            )
        
        logger.info("Training completed!")
        return history
    
    def _update_arcface_scale(self, new_scale: float) -> None:
        """Update ArcFace scale during training."""
        for layer in self.model.layers:
            if hasattr(layer, 'scale'):
                layer.scale = new_scale
                logger.info(f"Updated ArcFace scale to {new_scale}")
                break
    
    def _combine_histories(self, histories: List[keras.callbacks.History]) -> keras.callbacks.History:
        """Combine multiple training histories."""
        combined = keras.callbacks.History()
        combined.history = {}
        
        for history in histories:
            for key, values in history.history.items():
                if key not in combined.history:
                    combined.history[key] = []
                combined.history[key].extend(values)
        
        return combined
    
    def evaluate_model(self) -> Dict[str, float]:
        """Evaluate the trained model."""
        if self.datasets is None:
            self.prepare_data()
        
        train_ds, val_ds, test_ds = self.datasets
        
        logger.info("Evaluating model...")
        
        # Evaluate on test set
        test_results = self.model.evaluate(test_ds, verbose=0)
        test_loss, test_accuracy = test_results
        
        # Evaluate on validation set
        val_results = self.model.evaluate(val_ds, verbose=0)
        val_loss, val_accuracy = val_results
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'val_loss': val_loss,
            'val_accuracy': val_accuracy
        }
        
        logger.info("Evaluation results:")
        for key, value in results.items():
            logger.info(f"  {key}: {value:.4f}")
        
        return results
    
    def save_embedding_model(self, save_path: str = None) -> str:
        """
        Save the embedding model (without classification layer).
        
        Args:
            save_path: Path to save embedding model
            
        Returns:
            Path where model was saved
        """
        if save_path is None:
            save_path = self.model_save_path.replace('.h5', '_embedding.h5')
        
        if self.basic_model is None:
            logger.error("No embedding model to save")
            return None
        
        self.basic_model.save(save_path)
        logger.info(f"Embedding model saved to: {save_path}")
        return save_path


def main():
    """Main training function."""
    logger.info("Starting GhostFaceNet training pipeline...")
    
    # Configuration - now defaults to compressed datasets for faster training
    config = {
        'data_dir': 'dataset_compressed',  # Use compressed datasets by default
        'model_save_path': 'models/ghostface_lfw.h5',
        'batch_size': 32,  # Reduced for memory efficiency
        'emb_dim': 512,
        'quality_threshold': 0.5,
        'model_width': 1.3,
        'model_version': 'ghostnetv1',
        'epochs': 30,
        'learning_rate': 0.001,
        'optimizer': 'adam',
        'progressive_training': True
    }
    
    logger.info("Training configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    
    # Initialize trainer
    trainer = GhostFaceNetTrainer(
        data_dir=config['data_dir'],
        model_save_path=config['model_save_path'],
        batch_size=config['batch_size'],
        emb_dim=config['emb_dim'],
        quality_threshold=config['quality_threshold'],
        model_width=config['model_width'],
        model_version=config['model_version']
    )
    
    try:
        # Train model
        history = trainer.train(
            epochs=config['epochs'],
            learning_rate=config['learning_rate'],
            optimizer=config['optimizer'],
            progressive_training=config['progressive_training']
        )
        
        # Evaluate model
        results = trainer.evaluate_model()
        
        # Save embedding model
        embedding_path = trainer.save_embedding_model()
        
        logger.info("✅ Training pipeline completed successfully!")
        logger.info(f"Full model saved to: {config['model_save_path']}")
        logger.info(f"Embedding model saved to: {embedding_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
        return False


if __name__ == "__main__":
    success = main()