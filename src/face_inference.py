#!/usr/bin/env python3
"""
Face Recognition Inference Script
Provides face verification and identification capabilities using trained GhostFaceNet
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
import logging
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path

# Add GhostFaceNets directory to Python path
sys.path.append('../GhostFaceNets')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FaceRecognitionInference:
    """
    Face recognition inference engine using trained GhostFaceNet embeddings.
    Supports both face verification (1:1) and identification (1:N).
    """
    
    def __init__(self, 
                 model_path: str,
                 similarity_threshold: float = 0.5,
                 target_size: Tuple[int, int] = (112, 112)):
        """
        Initialize the face recognition inference engine.
        
        Args:
            model_path: Path to trained embedding model
            similarity_threshold: Threshold for face verification
            target_size: Target image size (H, W)
        """
        self.model_path = model_path
        self.similarity_threshold = similarity_threshold
        self.target_size = target_size
        
        # Load model
        self.model = None
        self.load_model()
        
        # Face database for identification
        self.face_database = {}
        self.database_embeddings = {}
        
        logger.info(f"Face recognition inference initialized")
        logger.info(f"  Model: {model_path}")
        logger.info(f"  Similarity threshold: {similarity_threshold}")
        logger.info(f"  Target size: {target_size}")
    
    def load_model(self) -> None:
        """Load the trained embedding model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        logger.info(f"Loading embedding model from: {self.model_path}")
        
        try:
            self.model = keras.models.load_model(self.model_path, compile=False)
            logger.info(f"Model loaded successfully: {self.model.count_params():,} parameters")
            
            # Test model with dummy input
            dummy_input = np.random.random((1, 112, 112, 3)).astype(np.float32)
            test_output = self.model.predict(dummy_input, verbose=0)
            logger.info(f"Model test successful, embedding dim: {test_output.shape[1]}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def preprocess_image(self, image: Union[str, np.ndarray]) -> np.ndarray:
        """
        Preprocess face image for inference.
        
        Args:
            image: Image path or numpy array
            
        Returns:
            Preprocessed image array
        """
        # Load image if path provided
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image.copy()
        
        # Resize to target size
        img = cv2.resize(img, self.target_size)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def extract_embedding(self, image: Union[str, np.ndarray]) -> np.ndarray:
        """
        Extract embedding from face image.
        
        Args:
            image: Image path or numpy array
            
        Returns:
            Normalized embedding vector
        """
        # Preprocess image
        preprocessed = self.preprocess_image(image)
        
        # Extract embedding
        embedding = self.model.predict(preprocessed, verbose=0)
        
        # L2 normalize
        embedding = tf.nn.l2_normalize(embedding, axis=1)
        
        return embedding[0]  # Remove batch dimension
    
    def compute_similarity(self, 
                          embedding1: np.ndarray, 
                          embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity score
        """
        # Compute cosine similarity (dot product for normalized vectors)
        similarity = np.dot(embedding1, embedding2)
        return float(similarity)
    
    def verify_faces(self, 
                    image1: Union[str, np.ndarray], 
                    image2: Union[str, np.ndarray]) -> Dict[str, Union[float, bool]]:
        """
        Verify if two face images belong to the same person.
        
        Args:
            image1: First face image
            image2: Second face image
            
        Returns:
            Dictionary containing similarity score and verification result
        """
        logger.info("Performing face verification...")
        
        try:
            # Extract embeddings
            embedding1 = self.extract_embedding(image1)
            embedding2 = self.extract_embedding(image2)
            
            # Compute similarity
            similarity = self.compute_similarity(embedding1, embedding2)
            
            # Make verification decision
            is_same_person = similarity >= self.similarity_threshold
            
            result = {
                'similarity': similarity,
                'is_same_person': is_same_person,
                'threshold': self.similarity_threshold,
                'confidence': abs(similarity - self.similarity_threshold)
            }
            
            logger.info(f"Verification result: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Face verification failed: {str(e)}")
            raise
    
    def add_face_to_database(self, 
                           person_id: str, 
                           image: Union[str, np.ndarray],
                           metadata: Optional[Dict] = None) -> None:
        """
        Add a face to the identification database.
        
        Args:
            person_id: Unique identifier for the person
            image: Face image
            metadata: Optional metadata dictionary
        """
        try:
            # Extract embedding
            embedding = self.extract_embedding(image)
            
            # Store in database
            self.database_embeddings[person_id] = embedding
            self.face_database[person_id] = {
                'embedding': embedding,
                'metadata': metadata or {},
                'added_timestamp': np.datetime64('now')
            }
            
            logger.info(f"Added {person_id} to face database")
            
        except Exception as e:
            logger.error(f"Failed to add {person_id} to database: {str(e)}")
            raise
    
    def identify_face(self, 
                     image: Union[str, np.ndarray],
                     top_k: int = 5) -> List[Dict]:
        """
        Identify a face against the database.
        
        Args:
            image: Query face image
            top_k: Number of top matches to return
            
        Returns:
            List of top matches with similarity scores
        """
        if not self.face_database:
            logger.warning("Face database is empty")
            return []
        
        logger.info(f"Identifying face against {len(self.face_database)} known faces...")
        
        try:
            # Extract query embedding
            query_embedding = self.extract_embedding(image)
            
            # Compute similarities with all database faces
            similarities = []
            for person_id, face_data in self.face_database.items():
                similarity = self.compute_similarity(query_embedding, face_data['embedding'])
                similarities.append({
                    'person_id': person_id,
                    'similarity': similarity,
                    'metadata': face_data['metadata'],
                    'is_match': similarity >= self.similarity_threshold
                })
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x['similarity'], reverse=True)
            
            # Return top K matches
            top_matches = similarities[:top_k]
            
            logger.info(f"Top match: {top_matches[0]['person_id']} (similarity: {top_matches[0]['similarity']:.3f})")
            
            return top_matches
            
        except Exception as e:
            logger.error(f"Face identification failed: {str(e)}")
            raise
    
    def batch_verify(self, 
                    image_pairs: List[Tuple[Union[str, np.ndarray], Union[str, np.ndarray]]]) -> List[Dict]:
        """
        Perform batch face verification on multiple image pairs.
        
        Args:
            image_pairs: List of image pair tuples
            
        Returns:
            List of verification results
        """
        logger.info(f"Performing batch verification on {len(image_pairs)} pairs...")
        
        results = []
        for i, (img1, img2) in enumerate(image_pairs):
            try:
                result = self.verify_faces(img1, img2)
                result['pair_id'] = i
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process pair {i}: {str(e)}")
                results.append({
                    'pair_id': i,
                    'error': str(e),
                    'similarity': 0.0,
                    'is_same_person': False
                })
        
        logger.info(f"Batch verification completed: {len(results)} results")
        return results
    
    def save_face_database(self, save_path: str) -> None:
        """
        Save the face database to disk.
        
        Args:
            save_path: Path to save the database
        """
        try:
            # Convert embeddings to serializable format
            serializable_db = {}
            for person_id, face_data in self.face_database.items():
                serializable_db[person_id] = {
                    'embedding': face_data['embedding'].tolist(),
                    'metadata': face_data['metadata'],
                    'added_timestamp': str(face_data['added_timestamp'])
                }
            
            # Save as numpy file
            np.savez_compressed(save_path, 
                              database=serializable_db,
                              threshold=self.similarity_threshold)
            
            logger.info(f"Face database saved to: {save_path}")
            
        except Exception as e:
            logger.error(f"Failed to save database: {str(e)}")
            raise
    
    def load_face_database(self, load_path: str) -> None:
        """
        Load face database from disk.
        
        Args:
            load_path: Path to load the database from
        """
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Database file not found: {load_path}")
        
        try:
            # Load database
            data = np.load(load_path, allow_pickle=True)
            serializable_db = data['database'].item()
            
            # Convert back to numpy arrays
            self.face_database = {}
            self.database_embeddings = {}
            
            for person_id, face_data in serializable_db.items():
                embedding = np.array(face_data['embedding'])
                self.face_database[person_id] = {
                    'embedding': embedding,
                    'metadata': face_data['metadata'],
                    'added_timestamp': face_data['added_timestamp']
                }
                self.database_embeddings[person_id] = embedding
            
            logger.info(f"Face database loaded from: {load_path}")
            logger.info(f"Loaded {len(self.face_database)} faces")
            
        except Exception as e:
            logger.error(f"Failed to load database: {str(e)}")
            raise
    
    def get_database_stats(self) -> Dict[str, Union[int, List[str]]]:
        """Get statistics about the face database."""
        return {
            'total_faces': len(self.face_database),
            'person_ids': list(self.face_database.keys()),
            'embedding_dim': len(list(self.database_embeddings.values())[0]) if self.database_embeddings else 0
        }


def demo_verification():
    """Demo function for face verification."""
    logger.info("Running face verification demo...")
    
    model_path = "models/ghostface_lfw_embedding.h5"
    
    if not os.path.exists(model_path):
        logger.error("Model not found. Please train the model first.")
        return False
    
    try:
        # Initialize inference engine
        face_engine = FaceRecognitionInference(
            model_path=model_path,
            similarity_threshold=0.5
        )
        
        logger.info("✅ Face recognition inference engine initialized successfully!")
        logger.info(f"Model parameters: {face_engine.model.count_params():,}")
        
        # Test with dummy images (would use real images in practice)
        dummy_img1 = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        dummy_img2 = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        
        # Test verification
        result = face_engine.verify_faces(dummy_img1, dummy_img2)
        logger.info(f"Demo verification result: {result}")
        
        # Test database operations
        face_engine.add_face_to_database("person_1", dummy_img1, {"name": "Test Person"})
        matches = face_engine.identify_face(dummy_img2, top_k=1)
        logger.info(f"Demo identification result: {matches}")
        
        # Test database save/load
        db_path = "face_database_demo.npz"
        face_engine.save_face_database(db_path)
        
        stats = face_engine.get_database_stats()
        logger.info(f"Database stats: {stats}")
        
        logger.info("✅ All demo operations completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Demo failed: {str(e)}")
        return False


if __name__ == "__main__":
    success = demo_verification()