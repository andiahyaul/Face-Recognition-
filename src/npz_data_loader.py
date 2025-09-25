#!/usr/bin/env python3
"""
NPZ Data Loader for Face Verification Pairs
Adapts NPZ verification pairs format for GhostFaceNet training
"""

import os
import numpy as np
import tensorflow as tf
from typing import Tuple, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NPZFaceVerificationLoader:
    """
    Custom data loader for NPZ face verification pairs.
    Converts verification pairs into individual samples for identity-based training.
    """
    
    def __init__(self,
                 data_dir: str = "../dataset_compressed",
                 batch_size: int = 32,
                 target_size: Tuple[int, int] = (112, 112),
                 quality_threshold: float = 0.5,
                 prefer_original: bool = False):
        """
        Initialize the NPZ data loader.

        Args:
            data_dir: Path to dataset directory containing NPZ files
            batch_size: Training batch size
            target_size: Target image dimensions (H, W)
            quality_threshold: Minimum quality score threshold
            prefer_original: If True, prioritize original float32 files over compressed
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.target_size = target_size
        self.quality_threshold = quality_threshold
        self.prefer_original = prefer_original

        # Data containers
        self.train_data = None
        self.val_data = None
        self.test_data = None
        
        # Dataset statistics
        self.num_identities = 0
        self.samples_per_identity = {}
        
        logger.info(f"Initialized NPZ loader with batch_size={batch_size}, target_size={target_size}")
        logger.info(f"Data directory: {data_dir}, prefer_original: {prefer_original}")
    
    def load_npz_data(self) -> None:
        """Load all NPZ files and extract face verification pairs with auto-dtype detection."""

        # File patterns with priority: compressed first (fp16, uint8) then clean, then original
        # Order is reversed if prefer_original=True for backward compatibility
        if self.prefer_original:
            file_patterns = [
                ("train_data.npz", "val_data.npz", "test_data.npz"),  # Original (priority when prefer_original=True)
                ("train_data_clean.npz", "val_data_clean.npz", "test_data_clean.npz"),  # Regenerated
                ("train_data_clean_fp16.npz", "val_data_clean_fp16.npz", "test_data_clean_fp16.npz"),  # float16
                ("train_data_clean_uint8.npz", "val_data_clean_uint8.npz", "test_data_clean_uint8.npz"),  # uint8
            ]
        else:
            file_patterns = [
                ("train_data_clean_fp16.npz", "val_data_clean_fp16.npz", "test_data_clean_fp16.npz"),  # float16 (default priority)
                ("train_data_clean_uint8.npz", "val_data_clean_uint8.npz", "test_data_clean_uint8.npz"),  # uint8
                ("train_data_clean.npz", "val_data_clean.npz", "test_data_clean.npz"),  # Regenerated clean
                ("train_data.npz", "val_data.npz", "test_data.npz"),  # Original (fallback)
            ]

        logger.info("Loading NPZ data files with auto-detection...")

        # Find the best available pattern
        selected_pattern = None
        for train_file, val_file, test_file in file_patterns:
            train_path = os.path.join(self.data_dir, train_file)
            val_path = os.path.join(self.data_dir, val_file)
            test_path = os.path.join(self.data_dir, test_file)

            if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
                selected_pattern = (train_path, val_path, test_path)
                logger.info(f"Using dataset pattern: {train_file}, {val_file}, {test_file}")
                break

        if selected_pattern is None:
            raise FileNotFoundError(f"No complete dataset found in {self.data_dir}. "
                                  f"Tried patterns: {file_patterns}")

        train_path, val_path, test_path = selected_pattern

        # Load and process each split
        self.train_data = self._load_and_process_split(train_path, "training")
        self.val_data = self._load_and_process_split(val_path, "validation")
        self.test_data = self._load_and_process_split(test_path, "test")

    def _load_and_process_split(self, file_path: str, split_name: str) -> Dict[str, np.ndarray]:
        """
        Load and process a single split with dtype auto-detection and conversion.

        Args:
            file_path: Path to NPZ file
            split_name: Name for logging

        Returns:
            Processed split data dictionary
        """
        logger.info(f"Loading {split_name} split from: {file_path}")

        try:
            split_data = np.load(file_path, allow_pickle=True)
            logger.info(f"Loaded {split_name} data: {len(split_data['labels'])} pairs")

            # Detect and log dtypes
            images1_dtype = split_data['images1'].dtype
            images2_dtype = split_data['images2'].dtype
            logger.info(f"{split_name} image dtypes: {images1_dtype}, {images2_dtype}")

            # Process based on detected dtype
            processed_data = {}

            for key, array in split_data.items():
                if key in ['images1', 'images2']:
                    processed_data[key] = self._process_image_array(array, f"{split_name}_{key}")
                else:
                    # Keep other arrays unchanged
                    processed_data[key] = array

            # Validate processed data
            self._validate_split_data(processed_data, split_name)

            return processed_data

        except Exception as e:
            logger.error(f"Failed to load {split_name} data from {file_path}: {e}")
            raise

    def _process_image_array(self, array: np.ndarray, array_name: str) -> np.ndarray:
        """
        Process image array with dtype-aware conversion to float32.

        Args:
            array: Input image array
            array_name: Array name for logging

        Returns:
            Processed array in float32 [0,1] range
        """
        original_dtype = array.dtype
        original_shape = array.shape

        logger.info(f"Processing {array_name}: {original_shape} {original_dtype}")

        # Convert based on input dtype
        if original_dtype == np.float32:
            # Already float32, ensure range [0,1]
            processed_array = array.astype(np.float32)
            if processed_array.max() > 1.0:
                logger.info(f"  Normalizing {array_name} from [0,255] to [0,1]")
                processed_array = processed_array / 255.0

        elif original_dtype == np.float16:
            # Convert from float16 to float32
            logger.info(f"  Converting {array_name} from float16 to float32")
            processed_array = array.astype(np.float32)
            # Assume already in [0,1] range for float16

        elif original_dtype == np.uint8:
            # Convert from uint8 to float32 [0,1]
            logger.info(f"  Converting {array_name} from uint8 to float32 [0,1]")
            processed_array = array.astype(np.float32) / 255.0

        else:
            # Fallback: try to convert to float32
            logger.warning(f"  Unknown dtype {original_dtype} for {array_name}, converting to float32")
            processed_array = array.astype(np.float32)
            if processed_array.max() > 1.0:
                processed_array = processed_array / 255.0

        # Final validation and assertions
        assert processed_array.dtype == np.float32, f"Final dtype should be float32, got {processed_array.dtype}"
        assert 0.0 <= processed_array.min(), f"Values below 0.0 in {array_name}: min={processed_array.min()}"
        assert processed_array.max() <= 1.0, f"Values above 1.0 in {array_name}: max={processed_array.max()}"
        assert not np.isnan(processed_array).any(), f"NaN values found in {array_name}"

        logger.info(f"  Final {array_name}: {processed_array.shape} float32 [{processed_array.min():.3f}, {processed_array.max():.3f}]")

        return processed_array

    def _validate_split_data(self, split_data: Dict[str, np.ndarray], split_name: str) -> None:
        """
        Validate processed split data integrity.

        Args:
            split_data: Processed split data
            split_name: Split name for logging
        """
        required_keys = ['images1', 'images2', 'labels', 'quality1', 'quality2', 'paths1', 'paths2']

        # Check required keys
        missing_keys = [key for key in required_keys if key not in split_data]
        if missing_keys:
            raise ValueError(f"Missing keys in {split_name}: {missing_keys}")

        # Check array lengths match
        expected_length = len(split_data['labels'])
        for key in required_keys:
            if len(split_data[key]) != expected_length:
                raise ValueError(f"Length mismatch in {split_name}: {key} has {len(split_data[key])}, expected {expected_length}")

        # Check image shapes
        images1_shape = split_data['images1'].shape
        images2_shape = split_data['images2'].shape
        if images1_shape != images2_shape:
            raise ValueError(f"Image shape mismatch in {split_name}: {images1_shape} vs {images2_shape}")

        # Check expected image dimensions
        if len(images1_shape) != 4 or images1_shape[1:] != (112, 112, 3):
            raise ValueError(f"Unexpected image shape in {split_name}: {images1_shape}, expected (N, 112, 112, 3)")

        # Check labels are binary
        unique_labels = np.unique(split_data['labels'])
        if not all(label in [0, 1] for label in unique_labels):
            raise ValueError(f"Invalid labels in {split_name}: {unique_labels}, expected only 0 and 1")

        logger.info(f"✅ {split_name} split validation passed: {expected_length} pairs, shapes OK, dtypes OK")
    
    def extract_individual_faces(self, split_data: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract individual faces from verification pairs and create pseudo-identities.
        
        Args:
            split_data: NPZ data dictionary containing images1, images2, labels, etc.
            
        Returns:
            Tuple of (images, labels, quality_scores)
        """
        images1 = split_data['images1']
        images2 = split_data['images2']
        pair_labels = split_data['labels']
        quality1 = split_data['quality1']
        quality2 = split_data['quality2']
        paths1 = split_data['paths1']
        paths2 = split_data['paths2']
        
        # Combine all individual faces
        all_images = np.concatenate([images1, images2], axis=0)
        all_qualities = np.concatenate([quality1, quality2], axis=0)
        all_paths = np.concatenate([paths1, paths2], axis=0)
        
        # Filter by quality threshold
        quality_mask = all_qualities >= self.quality_threshold
        filtered_images = all_images[quality_mask]
        filtered_qualities = all_qualities[quality_mask]
        filtered_paths = all_paths[quality_mask]
        
        # Create pseudo-identities from paths
        # Extract person names from original LFW paths
        identity_labels = []
        path_to_identity = {}
        current_identity = 0
        
        for path in filtered_paths:
            # Extract person name from LFW path structure
            # Expected format: ../../data/raw/lfw-deepfunneled/lfw-deepfunneled/Person_Name/Person_Name_0001.jpg
            path_str = str(path) if isinstance(path, bytes) else path
            path_parts = path_str.split('/')
            
            # Find the person name (should be the second to last directory)
            if len(path_parts) >= 2:
                person_name = path_parts[-2]  # Get the directory name containing the person
            else:
                # Fallback: use the filename without extension and number
                filename = os.path.basename(path_str)
                person_name = '_'.join(filename.split('_')[:-1])  # Remove the number part
            
            if person_name not in path_to_identity:
                path_to_identity[person_name] = current_identity
                current_identity += 1
            
            identity_labels.append(path_to_identity[person_name])
        
        identity_labels = np.array(identity_labels)
        self.num_identities = max(self.num_identities, len(path_to_identity))
        
        logger.info(f"Extracted {len(filtered_images)} faces from {len(images1)} pairs")
        logger.info(f"Found {len(path_to_identity)} unique identities")
        logger.info(f"Quality filtering: {np.sum(quality_mask)}/{len(quality_mask)} samples passed")
        
        return filtered_images, identity_labels, filtered_qualities
    
    def create_tf_dataset(self, images: np.ndarray, labels: np.ndarray, 
                         is_training: bool = True) -> tf.data.Dataset:
        """
        Create TensorFlow dataset from numpy arrays.
        
        Args:
            images: Face images array (N, H, W, C)
            labels: Identity labels array (N,)
            is_training: Whether this is for training (enables augmentation)
            
        Returns:
            TensorFlow dataset
        """
        # Images should already be processed to float32 [0,1] by _process_image_array
        # but add safety check
        if images.dtype != np.float32:
            logger.warning(f"Unexpected dtype in create_tf_dataset: {images.dtype}, converting to float32")
            images = images.astype(np.float32)

        if not (0.0 <= images.min() and images.max() <= 1.0):
            logger.warning(f"Values outside [0,1] range in create_tf_dataset: [{images.min():.3f}, {images.max():.3f}]")
            if images.max() > 1.0:
                images = images / 255.0
        
        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices((images, labels))
        
        if is_training:
            # Shuffle training data
            dataset = dataset.shuffle(buffer_size=min(10000, len(images)))
        
        # Batch the dataset
        dataset = dataset.batch(self.batch_size)
        
        if is_training:
            # Add data augmentation for training
            dataset = dataset.map(self._augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Prefetch for performance
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def _augment_batch(self, images_batch: tf.Tensor, labels_batch: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Apply data augmentation to a batch of images.
        
        Args:
            images_batch: Batch of images
            labels_batch: Batch of labels
            
        Returns:
            Augmented batch
        """
        # Random horizontal flip
        images_batch = tf.image.random_flip_left_right(images_batch)
        
        # Random brightness adjustment
        images_batch = tf.image.random_brightness(images_batch, max_delta=0.1)
        
        # Random contrast adjustment
        images_batch = tf.image.random_contrast(images_batch, lower=0.9, upper=1.1)
        
        # Ensure values stay in [0, 1] range
        images_batch = tf.clip_by_value(images_batch, 0.0, 1.0)
        
        return images_batch, labels_batch
    
    def prepare_datasets(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Prepare training, validation, and test datasets.
        
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        if self.train_data is None:
            self.load_npz_data()
        
        # Extract individual faces from verification pairs
        logger.info("Processing training data...")
        train_images, train_labels, train_qualities = self.extract_individual_faces(self.train_data)
        
        logger.info("Processing validation data...")
        val_images, val_labels, val_qualities = self.extract_individual_faces(self.val_data)
        
        logger.info("Processing test data...")
        test_images, test_labels, test_qualities = self.extract_individual_faces(self.test_data)
        
        # Create TensorFlow datasets
        train_dataset = self.create_tf_dataset(train_images, train_labels, is_training=True)
        val_dataset = self.create_tf_dataset(val_images, val_labels, is_training=False)
        test_dataset = self.create_tf_dataset(test_images, test_labels, is_training=False)
        
        logger.info(f"Datasets prepared successfully!")
        logger.info(f"Total identities: {self.num_identities}")
        logger.info(f"Training samples: {len(train_images)}")
        logger.info(f"Validation samples: {len(val_images)}")
        logger.info(f"Test samples: {len(test_images)}")
        
        return train_dataset, val_dataset, test_dataset
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """
        Get comprehensive dataset information.
        
        Returns:
            Dictionary containing dataset statistics
        """
        return {
            'num_identities': self.num_identities,
            'batch_size': self.batch_size,
            'target_size': self.target_size,
            'quality_threshold': self.quality_threshold,
            'train_pairs': len(self.train_data['labels']) if self.train_data else 0,
            'val_pairs': len(self.val_data['labels']) if self.val_data else 0,
            'test_pairs': len(self.test_data['labels']) if self.test_data else 0,
        }


def test_data_loader():
    """Test function to verify the data loader works correctly."""
    logger.info("Testing NPZ Data Loader...")
    
    loader = NPZFaceVerificationLoader(
        data_dir="../dataset_compressed",  # Use compressed by default
        batch_size=8,
        quality_threshold=0.5
    )
    
    try:
        train_ds, val_ds, test_ds = loader.prepare_datasets()
        
        # Test batch shapes
        for batch_images, batch_labels in train_ds.take(1):
            logger.info(f"Training batch shape: {batch_images.shape}")
            logger.info(f"Training labels shape: {batch_labels.shape}")
            logger.info(f"Image value range: [{tf.reduce_min(batch_images):.3f}, {tf.reduce_max(batch_images):.3f}]")
            break
        
        dataset_info = loader.get_dataset_info()
        logger.info("Dataset Info:")
        for key, value in dataset_info.items():
            logger.info(f"  {key}: {value}")
        
        logger.info("✅ Data loader test completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Data loader test failed: {str(e)}")
        return False


if __name__ == "__main__":
    # Run test when script is executed directly
    test_data_loader()