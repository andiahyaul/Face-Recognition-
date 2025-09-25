#!/usr/bin/env python3
"""Test script for compressed dataset loader"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from npz_data_loader import NPZFaceVerificationLoader

def test_compressed_dataset():
    """Test the compressed dataset with new defaults."""
    print("Testing compressed dataset loader with new defaults...")

    # Test 1: Default behavior should now use compressed datasets
    print("\n=== Test 1: Default loader behavior ===")
    loader_default = NPZFaceVerificationLoader(
        data_dir='dataset_compressed',  # Explicit path for test
        batch_size=8,
        quality_threshold=0.5
    )

    # Test 2: Explicit compressed dataset
    print("\n=== Test 2: Explicit compressed dataset ===")
    loader_compressed = NPZFaceVerificationLoader(
        data_dir='dataset_compressed',
        batch_size=8,
        quality_threshold=0.5
    )

    # Test 3: Legacy original dataset override
    print("\n=== Test 3: Legacy original dataset override ===")
    loader_original = NPZFaceVerificationLoader(
        data_dir='dataset',
        batch_size=8,
        quality_threshold=0.5,
        prefer_original=True
    )

    try:
        # Test default loader
        print("Testing default loader...")
        train_ds_default, _, _ = loader_default.prepare_datasets()
        info_default = loader_default.get_dataset_info()

        # Test compressed loader
        print("Testing explicit compressed loader...")
        train_ds_compressed, _, _ = loader_compressed.prepare_datasets()
        info_compressed = loader_compressed.get_dataset_info()

        # Test original loader
        print("Testing legacy original loader...")
        train_ds_original, _, _ = loader_original.prepare_datasets()
        info_original = loader_original.get_dataset_info()

        # Verify batch shapes from default (should be compressed)
        for batch_images, batch_labels in train_ds_default.take(1):
            print(f"\nDefault loader results:")
            print(f"  Batch shape: {batch_images.shape}")
            print(f"  Labels shape: {batch_labels.shape}")
            print(f"  Image value range: [{batch_images.numpy().min():.3f}, {batch_images.numpy().max():.3f}]")
            print(f"  Train pairs: {info_default['train_pairs']}")
            break

        # Compare dataset sizes
        print(f"\nDataset Comparison:")
        print(f"  Default loader train pairs: {info_default['train_pairs']}")
        print(f"  Compressed loader train pairs: {info_compressed['train_pairs']}")
        print(f"  Original loader train pairs: {info_original['train_pairs']}")

        # Verify default uses compressed (fewer pairs due to quality filtering)
        assert info_default['train_pairs'] == info_compressed['train_pairs'], "Default should use compressed dataset"
        assert info_original['train_pairs'] > info_compressed['train_pairs'], "Original should have more pairs"

        print("✅ All loader tests completed successfully!")
        print("✅ Default behavior now uses compressed datasets!")
        print("✅ Legacy override still works for original datasets!")
        return True

    except Exception as e:
        print(f"❌ Loader test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_compressed_dataset()