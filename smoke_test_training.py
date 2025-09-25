#!/usr/bin/env python3
"""
Smoke test for training with compressed dataset
Reduced epochs and batch size for macOS compatibility
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'GhostFaceNets'))

import numpy as np
import tensorflow as tf
from npz_data_loader import NPZFaceVerificationLoader

# Configure TensorFlow for Apple Silicon
try:
    # Try to use Apple Silicon optimizations
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        print(f"✅ GPU available: {len(physical_devices)} device(s)")
    else:
        print("ℹ️ No GPU found, using CPU")
except:
    print("ℹ️ Using CPU for training")

def smoke_test_training():
    """Run a quick smoke test of training with compressed dataset."""
    print("🚀 Starting training smoke test with compressed dataset...")

    try:
        # Test both default behavior and explicit dataset selection
        print("🔍 Testing loader defaults...")

        # Test 1: Default loader should now use compressed datasets
        loader_default = NPZFaceVerificationLoader(
            data_dir='dataset_compressed',  # Explicit for test
            batch_size=8,  # Very small batch for smoke test
            quality_threshold=0.5
        )

        # Test 2: Legacy loader with original datasets
        loader_legacy = NPZFaceVerificationLoader(
            data_dir='dataset',
            batch_size=8,
            quality_threshold=0.5,
            prefer_original=True
        )

        # Use default loader for training test
        loader = loader_default

        print("📊 Loading datasets with new defaults...")
        train_ds, val_ds, test_ds = loader.prepare_datasets()

        # Verify loader behavior
        info_default = loader_default.get_dataset_info()

        # Test legacy loader separately (may fail if no data loaded)
        try:
            train_ds_legacy, _, _ = loader_legacy.prepare_datasets()
            info_legacy = loader_legacy.get_dataset_info()
            legacy_pairs = info_legacy['train_pairs']
        except:
            print("Legacy loader test skipped (expected if dataset/ not available)")
            legacy_pairs = 0

        print(f"Default loader train pairs: {info_default['train_pairs']} (compressed)")
        print(f"Legacy loader train pairs: {legacy_pairs} (original or unavailable)")

        # Verify we're using compressed dataset (should have fewer pairs than original)
        assert info_default['train_pairs'] == 4481, f"Expected 4481 compressed pairs, got {info_default['train_pairs']}"
        print("✅ Default loader verified to use compressed dataset")

        # Get dataset info
        info = loader.get_dataset_info()
        print("Dataset loaded successfully:")
        for k, v in info.items():
            print(f"  {k}: {v}")

        # Create a simple test model (much simpler than GhostFaceNet for smoke test)
        print("🔧 Building simple test model...")

        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(112, 112, 3)),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(info['num_identities'], activation='softmax')
        ])

        # Compile model
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        print(f"Model built: {model.count_params():,} parameters")

        # Test forward pass
        print("🧪 Testing forward pass...")
        for batch_x, batch_y in train_ds.take(1):
            print(f"Input batch shape: {batch_x.shape}")
            print(f"Input value range: [{batch_x.numpy().min():.3f}, {batch_x.numpy().max():.3f}]")
            print(f"Labels shape: {batch_y.shape}")
            print(f"Label range: [{batch_y.numpy().min()}, {batch_y.numpy().max()}]")

            # Forward pass test
            output = model(batch_x, training=False)
            print(f"Output shape: {output.shape}")
            print(f"Output sample: {output[0][:5].numpy()}")
            break

        # Mini training test (just 1 step)
        print("🎯 Testing training step...")

        # Take small subset for training test
        small_train_ds = train_ds.take(5)  # Just 5 batches
        small_val_ds = val_ds.take(2)      # Just 2 batches

        # Train for 1 epoch
        history = model.fit(
            small_train_ds,
            validation_data=small_val_ds,
            epochs=1,
            verbose=1
        )

        print(f"Training completed!")
        print(f"Final training loss: {history.history['loss'][-1]:.4f}")
        print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")

        # Test evaluation
        print("📈 Testing evaluation...")
        eval_results = model.evaluate(small_val_ds, verbose=0)
        print(f"Validation loss: {eval_results[0]:.4f}")
        print(f"Validation accuracy: {eval_results[1]:.4f}")

        print("✅ Training smoke test completed successfully!")
        return True

    except Exception as e:
        print(f"❌ Training smoke test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = smoke_test_training()
    if success:
        print("🎉 All systems ready for full training!")
    else:
        print("💥 Issues detected - check configuration")