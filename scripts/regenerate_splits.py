#!/usr/bin/env python3
"""
Dataset Split Regeneration and Integrity Validation Script
Regenerates train/val/test splits from original NPZ data with rigorous validation
"""

import os
import sys
import numpy as np
import logging
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DatasetIntegrityValidator:
    """Validates dataset integrity with comprehensive checks."""

    def __init__(self):
        self.validation_results = {}

    def validate_split(self, split_data: Dict[str, np.ndarray], split_name: str) -> Dict[str, any]:
        """
        Perform comprehensive validation on a data split.

        Args:
            split_data: NPZ data dictionary
            split_name: Name of the split (train/val/test)

        Returns:
            Validation results dictionary
        """
        logger.info(f"Validating {split_name} split...")

        results = {
            'split_name': split_name,
            'timestamp': datetime.now().isoformat(),
            'passed': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }

        try:
            # Check required keys
            required_keys = ['images1', 'images2', 'labels', 'quality1', 'quality2', 'paths1', 'paths2']
            missing_keys = [key for key in required_keys if key not in split_data.keys()]
            if missing_keys:
                results['errors'].append(f"Missing required keys: {missing_keys}")
                results['passed'] = False

            # Validate images1
            images1 = split_data['images1']
            results['stats']['images1_shape'] = images1.shape
            results['stats']['images1_dtype'] = str(images1.dtype)
            results['stats']['images1_min'] = float(images1.min())
            results['stats']['images1_max'] = float(images1.max())
            results['stats']['images1_mean'] = float(images1.mean())

            # Check for NaN values
            if np.isnan(images1).any():
                results['errors'].append("images1 contains NaN values")
                results['passed'] = False

            # Check value range
            if not (0.0 <= images1.min() and images1.max() <= 1.0):
                results['errors'].append(f"images1 values out of [0,1] range: [{images1.min():.3f}, {images1.max():.3f}]")
                results['passed'] = False

            # Validate images2
            images2 = split_data['images2']
            results['stats']['images2_shape'] = images2.shape
            results['stats']['images2_dtype'] = str(images2.dtype)
            results['stats']['images2_min'] = float(images2.min())
            results['stats']['images2_max'] = float(images2.max())
            results['stats']['images2_mean'] = float(images2.mean())

            # Check for NaN values in images2
            if np.isnan(images2).any():
                results['errors'].append("images2 contains NaN values")
                results['passed'] = False

            # Check value range for images2
            if not (0.0 <= images2.min() and images2.max() <= 1.0):
                results['errors'].append(f"images2 values out of [0,1] range: [{images2.min():.3f}, {images2.max():.3f}]")
                results['passed'] = False

            # Check shape consistency
            if images1.shape != images2.shape:
                results['errors'].append(f"Shape mismatch: images1 {images1.shape} vs images2 {images2.shape}")
                results['passed'] = False

            # Validate labels
            labels = split_data['labels']
            results['stats']['num_pairs'] = len(labels)
            results['stats']['positive_pairs'] = int(np.sum(labels))
            results['stats']['negative_pairs'] = int(len(labels) - np.sum(labels))
            results['stats']['balance_ratio'] = float(np.sum(labels) / len(labels))

            # Check label values
            unique_labels = np.unique(labels)
            if not all(label in [0, 1] for label in unique_labels):
                results['errors'].append(f"Invalid label values: {unique_labels}")
                results['passed'] = False

            # Validate quality scores
            quality1 = split_data['quality1']
            quality2 = split_data['quality2']

            results['stats']['quality1_min'] = float(quality1.min())
            results['stats']['quality1_max'] = float(quality1.max())
            results['stats']['quality1_mean'] = float(quality1.mean())
            results['stats']['quality1_std'] = float(quality1.std())

            results['stats']['quality2_min'] = float(quality2.min())
            results['stats']['quality2_max'] = float(quality2.max())
            results['stats']['quality2_mean'] = float(quality2.mean())
            results['stats']['quality2_std'] = float(quality2.std())

            # Check for NaN in quality scores
            if np.isnan(quality1).any() or np.isnan(quality2).any():
                results['errors'].append("Quality scores contain NaN values")
                results['passed'] = False

            # Check quality range (should be reasonable scores)
            if quality1.min() < 0 or quality1.max() > 1:
                results['warnings'].append(f"quality1 range unusual: [{quality1.min():.3f}, {quality1.max():.3f}]")

            if quality2.min() < 0 or quality2.max() > 1:
                results['warnings'].append(f"quality2 range unusual: [{quality2.min():.3f}, {quality2.max():.3f}]")

            # Validate paths
            paths1 = split_data['paths1']
            paths2 = split_data['paths2']

            results['stats']['num_unique_paths1'] = len(np.unique(paths1))
            results['stats']['num_unique_paths2'] = len(np.unique(paths2))

            # Check path consistency (all should be strings and non-empty)
            for i, (p1, p2) in enumerate(zip(paths1[:100], paths2[:100])):  # Sample check
                if not isinstance(p1, (str, bytes)) or not isinstance(p2, (str, bytes)):
                    results['warnings'].append(f"Non-string path at index {i}")
                if len(str(p1)) == 0 or len(str(p2)) == 0:
                    results['warnings'].append(f"Empty path at index {i}")

            # Check array length consistency
            expected_length = len(labels)
            arrays_to_check = [
                ('images1', images1), ('images2', images2),
                ('quality1', quality1), ('quality2', quality2),
                ('paths1', paths1), ('paths2', paths2)
            ]

            for name, array in arrays_to_check:
                if len(array) != expected_length:
                    results['errors'].append(f"{name} length {len(array)} != expected {expected_length}")
                    results['passed'] = False

            # Memory usage estimation
            total_bytes = sum(array.nbytes if hasattr(array, 'nbytes') else sys.getsizeof(array)
                            for array in split_data.values())
            results['stats']['memory_usage_mb'] = total_bytes / (1024 * 1024)

            logger.info(f"Validation for {split_name}: {'✅ PASSED' if results['passed'] else '❌ FAILED'}")
            if results['errors']:
                logger.error(f"Errors in {split_name}: {results['errors']}")
            if results['warnings']:
                logger.warning(f"Warnings in {split_name}: {results['warnings']}")

        except Exception as e:
            results['errors'].append(f"Validation exception: {str(e)}")
            results['passed'] = False
            logger.error(f"Validation failed for {split_name}: {e}")

        return results


class DatasetRegenerator:
    """Regenerates dataset splits from original data with integrity checks."""

    def __init__(self,
                 dataset_dir: str = "dataset",
                 backup_dir: str = "dataset_backup",
                 output_dir: str = "dataset"):
        """
        Initialize dataset regenerator.

        Args:
            dataset_dir: Directory containing original NPZ files
            backup_dir: Directory to store backups
            output_dir: Directory to save regenerated files
        """
        self.dataset_dir = Path(dataset_dir)
        self.backup_dir = Path(backup_dir)
        self.output_dir = Path(output_dir)
        self.validator = DatasetIntegrityValidator()

        # Create directories
        self.backup_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)

        logger.info(f"Dataset regenerator initialized")
        logger.info(f"  Input: {self.dataset_dir}")
        logger.info(f"  Backup: {self.backup_dir}")
        logger.info(f"  Output: {self.output_dir}")

    def backup_original_data(self) -> bool:
        """Backup original NPZ files."""
        logger.info("Backing up original dataset files...")

        backup_success = True
        splits = ['train_data.npz', 'val_data.npz', 'test_data.npz', 'dataset_info.json']

        for split_file in splits:
            original_path = self.dataset_dir / split_file
            backup_path = self.backup_dir / f"original_{split_file}"

            if original_path.exists():
                try:
                    import shutil
                    shutil.copy2(original_path, backup_path)
                    logger.info(f"✅ Backed up {split_file} to {backup_path}")
                except Exception as e:
                    logger.error(f"❌ Failed to backup {split_file}: {e}")
                    backup_success = False
            else:
                logger.warning(f"⚠️ Original file not found: {original_path}")

        return backup_success

    def load_and_validate_split(self, split_name: str) -> Tuple[Optional[Dict], Dict]:
        """Load and validate a data split."""
        split_path = self.dataset_dir / f"{split_name}_data.npz"

        if not split_path.exists():
            logger.error(f"Split file not found: {split_path}")
            return None, {'passed': False, 'errors': [f"File not found: {split_path}"]}

        logger.info(f"Loading {split_name} split from {split_path}")

        try:
            split_data = np.load(split_path, allow_pickle=True)
            logger.info(f"Loaded {split_name} split with keys: {list(split_data.keys())}")

            # Validate the split
            validation_results = self.validator.validate_split(split_data, split_name)

            return split_data, validation_results

        except Exception as e:
            logger.error(f"Failed to load {split_name} split: {e}")
            return None, {'passed': False, 'errors': [f"Load error: {str(e)}"]}

    def regenerate_split(self, split_data: Dict[str, np.ndarray], split_name: str) -> bool:
        """
        Regenerate a split by applying quality filtering and cleanup.

        Args:
            split_data: Original split data
            split_name: Name of the split

        Returns:
            Success status
        """
        logger.info(f"Regenerating {split_name} split...")

        try:
            # Extract arrays
            images1 = split_data['images1']
            images2 = split_data['images2']
            labels = split_data['labels']
            quality1 = split_data['quality1']
            quality2 = split_data['quality2']
            paths1 = split_data['paths1']
            paths2 = split_data['paths2']

            original_count = len(labels)
            logger.info(f"Original {split_name} count: {original_count}")

            # Apply quality filtering (keep pairs where both images meet threshold)
            quality_threshold = 0.5
            quality_mask = (quality1 >= quality_threshold) & (quality2 >= quality_threshold)

            # Apply NaN filtering
            nan_mask1 = ~(np.isnan(images1).any(axis=(1,2,3)) | np.isnan(quality1))
            nan_mask2 = ~(np.isnan(images2).any(axis=(1,2,3)) | np.isnan(quality2))
            nan_mask = nan_mask1 & nan_mask2

            # Apply range filtering
            range_mask1 = (images1.min(axis=(1,2,3)) >= 0.0) & (images1.max(axis=(1,2,3)) <= 1.0)
            range_mask2 = (images2.min(axis=(1,2,3)) >= 0.0) & (images2.max(axis=(1,2,3)) <= 1.0)
            range_mask = range_mask1 & range_mask2

            # Combine all masks
            final_mask = quality_mask & nan_mask & range_mask

            # Apply filtering
            filtered_images1 = images1[final_mask]
            filtered_images2 = images2[final_mask]
            filtered_labels = labels[final_mask]
            filtered_quality1 = quality1[final_mask]
            filtered_quality2 = quality2[final_mask]
            filtered_paths1 = paths1[final_mask]
            filtered_paths2 = paths2[final_mask]

            filtered_count = len(filtered_labels)
            logger.info(f"After filtering {split_name}: {filtered_count} pairs ({filtered_count/original_count:.1%} retained)")

            # Create regenerated split dictionary
            regenerated_split = {
                'images1': filtered_images1,
                'images2': filtered_images2,
                'labels': filtered_labels,
                'quality1': filtered_quality1,
                'quality2': filtered_quality2,
                'paths1': filtered_paths1,
                'paths2': filtered_paths2
            }

            # Save regenerated split
            output_path = self.output_dir / f"{split_name}_data_clean.npz"
            np.savez_compressed(output_path, **regenerated_split)
            logger.info(f"✅ Saved regenerated {split_name} to {output_path}")

            return True

        except Exception as e:
            logger.error(f"❌ Failed to regenerate {split_name}: {e}")
            return False

    def generate_integrity_report(self, validation_results: List[Dict]) -> str:
        """Generate comprehensive integrity report."""
        report_path = self.output_dir / "integrity_report.json"

        report = {
            'generation_timestamp': datetime.now().isoformat(),
            'validation_summary': {
                'total_splits': len(validation_results),
                'passed_splits': sum(1 for r in validation_results if r['passed']),
                'failed_splits': sum(1 for r in validation_results if not r['passed']),
            },
            'split_results': validation_results
        }

        # Save report
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"📊 Integrity report saved to {report_path}")

        # Print summary
        logger.info("=== INTEGRITY REPORT SUMMARY ===")
        logger.info(f"Total splits processed: {report['validation_summary']['total_splits']}")
        logger.info(f"Passed validation: {report['validation_summary']['passed_splits']}")
        logger.info(f"Failed validation: {report['validation_summary']['failed_splits']}")

        for result in validation_results:
            status = "✅ PASS" if result['passed'] else "❌ FAIL"
            logger.info(f"{result['split_name']}: {status}")
            if result['errors']:
                for error in result['errors']:
                    logger.info(f"  ERROR: {error}")

        return str(report_path)

    def run_complete_regeneration(self) -> bool:
        """Run complete dataset regeneration pipeline."""
        logger.info("🚀 Starting complete dataset regeneration pipeline...")

        # Step 1: Backup original data
        if not self.backup_original_data():
            logger.error("❌ Backup failed, aborting regeneration")
            return False

        # Step 2: Load and validate all splits
        splits = ['train', 'val', 'test']
        validation_results = []
        split_data_dict = {}

        for split_name in splits:
            split_data, validation_result = self.load_and_validate_split(split_name)
            validation_results.append(validation_result)

            if split_data is not None and validation_result['passed']:
                split_data_dict[split_name] = split_data
            else:
                logger.error(f"❌ Cannot proceed with {split_name} split due to validation failures")

        # Step 3: Check if any splits are ready for regeneration
        if not split_data_dict:
            logger.error("❌ No valid splits found, cannot regenerate dataset")
            return False

        # Step 4: Regenerate each valid split
        regeneration_success = True
        for split_name, split_data in split_data_dict.items():
            if not self.regenerate_split(split_data, split_name):
                regeneration_success = False

        # Step 5: Generate integrity report
        report_path = self.generate_integrity_report(validation_results)

        if regeneration_success:
            logger.info("✅ Dataset regeneration completed successfully!")
            logger.info(f"📊 Integrity report: {report_path}")
        else:
            logger.error("❌ Dataset regeneration completed with errors")

        return regeneration_success


def main():
    """Main regeneration function."""
    logger.info("Starting dataset split regeneration and integrity validation...")

    # Configuration
    config = {
        'dataset_dir': 'dataset',
        'backup_dir': 'dataset_backup',
        'output_dir': 'dataset'
    }

    logger.info("Regeneration configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    try:
        # Initialize regenerator
        regenerator = DatasetRegenerator(**config)

        # Run complete regeneration
        success = regenerator.run_complete_regeneration()

        if success:
            logger.info("🎉 Dataset regeneration pipeline completed successfully!")
            return True
        else:
            logger.error("💥 Dataset regeneration pipeline failed!")
            return False

    except Exception as e:
        logger.error(f"❌ Regeneration pipeline crashed: {str(e)}")
        return False


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)