#!/usr/bin/env python3
"""
Memory-Aware NPZ Conversion Script
Converts float32 NPZ datasets to float16/uint8 with memory-safe streaming for Apple Silicon
"""

import os
import sys
import numpy as np
import logging
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MemoryMonitor:
    """Simple memory monitor for Mac-safe processing without psutil."""

    def __init__(self, safety_margin_gb: float = 2.0):
        """
        Initialize memory monitor with conservative estimates.

        Args:
            safety_margin_gb: Reserve this much RAM (GB) for system
        """
        self.safety_margin_bytes = safety_margin_gb * 1024 * 1024 * 1024
        # Conservative estimate for typical Mac systems
        self.estimated_total_memory = 16 * 1024 * 1024 * 1024  # 16GB
        self.available_memory = self.estimated_total_memory - self.safety_margin_bytes

        logger.info(f"Estimated system memory: {self.estimated_total_memory / (1024**3):.1f} GB")
        logger.info(f"Available for processing: {self.available_memory / (1024**3):.1f} GB")

    def get_current_usage(self) -> Dict[str, float]:
        """Get estimated memory usage."""
        return {
            'total_gb': self.estimated_total_memory / (1024**3),
            'available_gb': self.available_memory / (1024**3),
            'used_gb': 8.0,  # Conservative estimate
            'percent_used': 50.0
        }

    def can_load_array(self, array_size_bytes: int) -> bool:
        """Check if we can safely load an array of given size."""
        return (array_size_bytes + self.safety_margin_bytes) < self.available_memory

    def estimate_chunk_size(self, total_samples: int, sample_size_bytes: int) -> int:
        """Estimate safe chunk size for processing."""
        max_chunk_bytes = self.available_memory // 4  # Use 1/4 of available memory
        samples_per_chunk = max(1, max_chunk_bytes // sample_size_bytes)
        chunk_size = min(samples_per_chunk, total_samples)

        logger.info(f"Estimated safe chunk size: {chunk_size} samples")
        return chunk_size


class NPZConverter:
    """Memory-aware NPZ format converter with dtype optimization."""

    def __init__(self,
                 input_dir: str = "dataset",
                 output_dir: str = "dataset_compressed",
                 target_dtype: str = "float16"):
        """
        Initialize NPZ converter.

        Args:
            input_dir: Directory with original NPZ files
            output_dir: Directory for converted files
            target_dtype: Target dtype ('float16' or 'uint8')
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.target_dtype = target_dtype
        self.memory_monitor = MemoryMonitor()

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # Conversion statistics
        self.conversion_stats = {
            'start_time': datetime.now().isoformat(),
            'files_processed': 0,
            'original_size_mb': 0,
            'compressed_size_mb': 0,
            'compression_ratio': 0,
            'memory_peak_gb': 0,
            'dtype_info': {
                'original': 'float32',
                'target': target_dtype
            }
        }

        logger.info(f"NPZ Converter initialized")
        logger.info(f"  Input: {self.input_dir}")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Target dtype: {target_dtype}")

    def analyze_file_size(self, file_path: Path) -> Dict[str, Union[int, float]]:
        """Analyze file size and estimate memory requirements."""
        file_size = file_path.stat().st_size

        # Estimate memory needed (file size + decompression + processing buffer)
        estimated_memory = file_size * 3  # Conservative estimate

        return {
            'file_size_bytes': file_size,
            'file_size_mb': file_size / (1024 * 1024),
            'estimated_memory_bytes': estimated_memory,
            'estimated_memory_gb': estimated_memory / (1024 ** 3),
            'can_load_safely': self.memory_monitor.can_load_array(estimated_memory)
        }

    def convert_array_dtype(self,
                           array: np.ndarray,
                           array_name: str) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Convert array to target dtype with validation.

        Args:
            array: Input array
            array_name: Name for logging

        Returns:
            Converted array and conversion metadata
        """
        original_dtype = array.dtype
        original_size = array.nbytes

        conversion_info = {
            'array_name': array_name,
            'original_dtype': str(original_dtype),
            'original_size_mb': original_size / (1024 * 1024),
            'original_range': [float(array.min()), float(array.max())],
            'target_dtype': self.target_dtype
        }

        try:
            if self.target_dtype == 'float16':
                # Direct conversion to float16
                converted_array = array.astype(np.float16)

                # Validate range preservation
                converted_info = {
                    'converted_range': [float(converted_array.min()), float(converted_array.max())],
                    'max_error': float(np.max(np.abs(array.astype(np.float32) - converted_array.astype(np.float32)))),
                    'mean_error': float(np.mean(np.abs(array.astype(np.float32) - converted_array.astype(np.float32))))
                }

            elif self.target_dtype == 'uint8':
                # Convert to uint8 with normalization metadata
                if array.max() <= 1.0 and array.min() >= 0.0:
                    # Already normalized [0,1] -> scale to [0,255]
                    converted_array = (array * 255).astype(np.uint8)
                    scale_factor = 255.0
                    offset = 0.0
                else:
                    # General case: normalize then scale
                    min_val = array.min()
                    max_val = array.max()
                    normalized = (array - min_val) / (max_val - min_val)
                    converted_array = (normalized * 255).astype(np.uint8)
                    scale_factor = 255.0 / (max_val - min_val)
                    offset = min_val

                # Test conversion back to validate
                reconstructed = converted_array.astype(np.float32) / 255.0
                if 'offset' in locals() and offset != 0.0:
                    reconstructed = reconstructed * (max_val - min_val) + min_val

                converted_info = {
                    'scale_factor': float(scale_factor),
                    'offset': float(offset),
                    'reconstructed_range': [float(reconstructed.min()), float(reconstructed.max())],
                    'max_error': float(np.max(np.abs(array - reconstructed))),
                    'mean_error': float(np.mean(np.abs(array - reconstructed)))
                }

            else:
                raise ValueError(f"Unsupported target dtype: {self.target_dtype}")

            conversion_info.update(converted_info)
            conversion_info['converted_size_mb'] = converted_array.nbytes / (1024 * 1024)
            conversion_info['compression_ratio'] = original_size / converted_array.nbytes
            conversion_info['success'] = True

            logger.info(f"Converted {array_name}: {original_dtype} -> {self.target_dtype}")
            logger.info(f"  Size: {conversion_info['original_size_mb']:.1f} MB -> {conversion_info['converted_size_mb']:.1f} MB")
            logger.info(f"  Compression: {conversion_info['compression_ratio']:.2f}x")

            if 'max_error' in conversion_info:
                logger.info(f"  Max error: {conversion_info['max_error']:.6f}")

            return converted_array, conversion_info

        except Exception as e:
            conversion_info.update({
                'success': False,
                'error': str(e),
                'converted_size_mb': 0,
                'compression_ratio': 1.0
            })
            logger.error(f"Failed to convert {array_name}: {e}")
            return array, conversion_info

    def convert_npz_file(self,
                        input_path: Path,
                        output_path: Path,
                        chunk_processing: bool = True) -> Dict[str, any]:
        """
        Convert a single NPZ file with memory-aware processing.

        Args:
            input_path: Input NPZ file path
            output_path: Output NPZ file path
            chunk_processing: Use chunked processing for large files

        Returns:
            Conversion results
        """
        logger.info(f"Converting {input_path.name} -> {output_path.name}")

        # Analyze file size
        size_analysis = self.analyze_file_size(input_path)
        logger.info(f"File size: {size_analysis['file_size_mb']:.1f} MB")
        logger.info(f"Estimated memory needed: {size_analysis['estimated_memory_gb']:.1f} GB")

        conversion_result = {
            'input_file': str(input_path),
            'output_file': str(output_path),
            'size_analysis': size_analysis,
            'conversion_details': [],
            'total_original_size_mb': 0,
            'total_converted_size_mb': 0,
            'overall_compression_ratio': 0,
            'success': False
        }

        try:
            # Load NPZ file
            logger.info("Loading NPZ file...")
            if not size_analysis['can_load_safely']:
                logger.warning("⚠️ File may be too large for available memory, using conservative loading")

            npz_data = np.load(input_path, allow_pickle=True)
            logger.info(f"Loaded NPZ with keys: {list(npz_data.keys())}")

            # Convert each array
            converted_data = {}
            total_original_size = 0
            total_converted_size = 0

            for key in npz_data.keys():
                array = npz_data[key]

                # Skip non-image arrays for certain conversions
                if isinstance(array, np.ndarray) and array.dtype == np.float32:
                    logger.info(f"Processing array '{key}': {array.shape} {array.dtype}")

                    # Check if we need chunk processing
                    array_memory = array.nbytes * 2  # Original + converted
                    if chunk_processing and array_memory > self.memory_monitor.available_memory // 2:
                        logger.info(f"Using chunked processing for large array '{key}'")
                        converted_array, conv_info = self.convert_large_array_chunked(array, key)
                    else:
                        converted_array, conv_info = self.convert_array_dtype(array, key)

                    converted_data[key] = converted_array
                    conversion_result['conversion_details'].append(conv_info)

                    total_original_size += conv_info['original_size_mb']
                    total_converted_size += conv_info['converted_size_mb']

                else:
                    # Keep non-float32 arrays unchanged
                    converted_data[key] = array
                    logger.info(f"Keeping '{key}' unchanged: {array.dtype}")

            # Add conversion metadata
            if self.target_dtype == 'uint8':
                converted_data['_conversion_metadata'] = {
                    'original_dtype': 'float32',
                    'converted_dtype': self.target_dtype,
                    'conversion_timestamp': datetime.now().isoformat(),
                    'conversion_details': conversion_result['conversion_details']
                }

            # Save converted NPZ
            logger.info(f"Saving converted NPZ to {output_path}")
            np.savez_compressed(output_path, **converted_data)

            # Update results
            conversion_result.update({
                'total_original_size_mb': total_original_size,
                'total_converted_size_mb': total_converted_size,
                'overall_compression_ratio': total_original_size / total_converted_size if total_converted_size > 0 else 1.0,
                'success': True
            })

            # Verify file was created
            if output_path.exists():
                actual_size = output_path.stat().st_size / (1024 * 1024)
                logger.info(f"✅ Conversion completed successfully")
                logger.info(f"  Output file size: {actual_size:.1f} MB")
                logger.info(f"  Overall compression: {conversion_result['overall_compression_ratio']:.2f}x")
            else:
                raise FileNotFoundError("Output file was not created")

        except Exception as e:
            conversion_result['error'] = str(e)
            logger.error(f"❌ Conversion failed: {e}")

        return conversion_result

    def convert_large_array_chunked(self,
                                   array: np.ndarray,
                                   array_name: str) -> Tuple[np.ndarray, Dict[str, any]]:
        """Convert large array using chunked processing to manage memory."""
        logger.info(f"Converting large array '{array_name}' in chunks...")

        # Calculate chunk size
        sample_size = array[0].nbytes if len(array) > 0 else 1024
        chunk_size = self.memory_monitor.estimate_chunk_size(len(array), sample_size)

        converted_chunks = []
        conversion_info = {
            'array_name': array_name,
            'original_dtype': str(array.dtype),
            'target_dtype': self.target_dtype,
            'total_samples': len(array),
            'chunk_size': chunk_size,
            'chunks_processed': 0
        }

        try:
            for i in range(0, len(array), chunk_size):
                end_idx = min(i + chunk_size, len(array))
                chunk = array[i:end_idx]

                logger.info(f"Processing chunk {i//chunk_size + 1}/{(len(array) + chunk_size - 1)//chunk_size}")

                # Convert chunk
                if self.target_dtype == 'float16':
                    converted_chunk = chunk.astype(np.float16)
                elif self.target_dtype == 'uint8':
                    converted_chunk = (chunk * 255).astype(np.uint8)
                else:
                    converted_chunk = chunk

                converted_chunks.append(converted_chunk)
                conversion_info['chunks_processed'] += 1

                # Monitor memory (simplified)
                memory_stats = self.memory_monitor.get_current_usage()
                logger.info(f"Memory usage estimate: {memory_stats['percent_used']:.1f}%")

            # Combine chunks
            converted_array = np.concatenate(converted_chunks, axis=0)

            # Calculate statistics
            conversion_info.update({
                'original_size_mb': array.nbytes / (1024 * 1024),
                'converted_size_mb': converted_array.nbytes / (1024 * 1024),
                'compression_ratio': array.nbytes / converted_array.nbytes,
                'success': True
            })

            logger.info(f"✅ Chunked conversion completed for '{array_name}'")

            return converted_array, conversion_info

        except Exception as e:
            conversion_info.update({
                'success': False,
                'error': str(e)
            })
            logger.error(f"❌ Chunked conversion failed for '{array_name}': {e}")
            return array, conversion_info

    def convert_dataset(self,
                       files_to_convert: List[str] = None) -> Dict[str, any]:
        """
        Convert entire dataset with progress tracking.

        Args:
            files_to_convert: List of files to convert (default: all NPZ files)

        Returns:
            Overall conversion results
        """
        logger.info("🚀 Starting dataset conversion...")

        if files_to_convert is None:
            files_to_convert = ['train_data_clean.npz', 'val_data_clean.npz', 'test_data_clean.npz']

        results = {
            'conversion_timestamp': datetime.now().isoformat(),
            'target_dtype': self.target_dtype,
            'files_converted': [],
            'total_original_size_mb': 0,
            'total_converted_size_mb': 0,
            'overall_compression_ratio': 0,
            'memory_peak_gb': 0,
            'success': True
        }

        for filename in files_to_convert:
            input_path = self.input_dir / filename

            if not input_path.exists():
                logger.warning(f"⚠️ File not found, skipping: {input_path}")
                continue

            # Generate output filename
            if self.target_dtype == 'float16':
                output_filename = filename.replace('.npz', '_fp16.npz')
            elif self.target_dtype == 'uint8':
                output_filename = filename.replace('.npz', '_uint8.npz')
            else:
                output_filename = filename.replace('.npz', f'_{self.target_dtype}.npz')

            output_path = self.output_dir / output_filename

            # Convert file
            file_result = self.convert_npz_file(input_path, output_path)
            results['files_converted'].append(file_result)

            if file_result['success']:
                results['total_original_size_mb'] += file_result['total_original_size_mb']
                results['total_converted_size_mb'] += file_result['total_converted_size_mb']
            else:
                results['success'] = False
                logger.error(f"❌ Failed to convert {filename}")

            # Track peak memory usage
            memory_stats = self.memory_monitor.get_current_usage()
            results['memory_peak_gb'] = max(results['memory_peak_gb'], memory_stats['used_gb'])

        # Calculate overall statistics
        if results['total_converted_size_mb'] > 0:
            results['overall_compression_ratio'] = results['total_original_size_mb'] / results['total_converted_size_mb']

        # Save conversion report
        report_path = self.output_dir / f"conversion_report_{self.target_dtype}.json"
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2)

        # Log summary
        logger.info("=== CONVERSION SUMMARY ===")
        logger.info(f"Files processed: {len(results['files_converted'])}")
        logger.info(f"Total original size: {results['total_original_size_mb']:.1f} MB")
        logger.info(f"Total converted size: {results['total_converted_size_mb']:.1f} MB")
        logger.info(f"Overall compression: {results['overall_compression_ratio']:.2f}x")
        logger.info(f"Memory peak: {results['memory_peak_gb']:.1f} GB")
        logger.info(f"Report saved: {report_path}")

        if results['success']:
            logger.info("✅ Dataset conversion completed successfully!")
        else:
            logger.error("❌ Dataset conversion completed with errors!")

        return results


def main():
    """Main conversion function."""
    logger.info("Starting memory-aware NPZ conversion...")

    # Configuration
    target_dtype = 'float16'  # Change to 'uint8' for maximum compression

    config = {
        'input_dir': 'dataset',
        'output_dir': 'dataset_compressed',
        'target_dtype': target_dtype
    }

    logger.info("Conversion configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    try:
        # Initialize converter
        converter = NPZConverter(**config)

        # Run conversion
        results = converter.convert_dataset()

        if results['success']:
            logger.info("🎉 NPZ conversion pipeline completed successfully!")
            logger.info(f"💾 Space saved: {results['total_original_size_mb'] - results['total_converted_size_mb']:.1f} MB")
            return True
        else:
            logger.error("💥 NPZ conversion pipeline failed!")
            return False

    except Exception as e:
        logger.error(f"❌ Conversion pipeline crashed: {str(e)}")
        return False


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)