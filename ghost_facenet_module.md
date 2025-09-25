# GhostFaceNet Training Module Documentation

## Overview

This document provides comprehensive information about the GhostFaceNet training module, including architecture details, hyperparameter optimization, dataset characteristics, and best practices for training face recognition models using the GhostFaceNet architecture.

## Architecture Details

### GhostFaceNet Architecture

GhostFaceNet is a lightweight face recognition model based on GhostNet architecture with the following characteristics:

- **Parameters**: Only 2.5 million parameters (10x smaller than typical face recognition models)
- **Efficiency**: Uses Ghost modules for efficient feature extraction
- **Performance**: Maintains state-of-the-art accuracy despite reduced complexity

### Key Components

1. **Ghost Modules**: Efficient feature generation using cheap operations
2. **ArcFace Loss**: Angular margin-based loss function for better face separation
3. **Generalized Mean Pooling (GDC)**: Output layer for robust feature extraction
4. **Progressive Training**: Two-phase training with increasing difficulty

## Dataset Characteristics

### Training Datasets Used in GhostFaceNet Paper

1. **MS1MV2 (MS1M-ArcFace)**
   - ~5.8 million face images
   - 85,164 unique identities
   - 112×112 pixel resolution

2. **MS1MV3 (MS1M-RetinaFace)**
   - ~5.1 million face images
   - 91,171 unique identities
   - 112×112 pixel resolution

### Evaluation Datasets

- **LFW (Labeled Faces in the Wild)**: 13,233 images, 5,749 people
- **AgeDB-30**: 12,240 images, 440 people with age variations
- **CFP-FP (Celebrities in Frontal-Profile)**: 500 people, 7,000 images

### Optimal Dataset Characteristics

1. **Samples per Identity**: 50-150 images per person
2. **Class Balance**: Relatively balanced identity distribution
3. **Pose Variation**: Various shooting angles (frontal, profile)
4. **Image Quality**: High-quality images with well-detected faces
5. **Lighting and Expression Variation**: Various lighting conditions and facial expressions

## Hyperparameter Configuration

### Model Parameters

```python
model_config = {
    "stem_model": "ghostnetv1",
    "dropout": 0,
    "emb_shape": 512,
    "output_layer": "GDC",
    "bn_momentum": 0.9,
    "bn_epsilon": 1e-5,
    "width": 1.3
}
```

### Training Parameters

```python
training_config = {
    "batch_size": 32,
    "epochs": 50,
    "lr_base": 0.1,
    "lr_decay": 0.1,
    "lr_decay_steps": [20, 40],
    "weight_decay": 5e-4,
    "optimizer": "SGD",
    "momentum": 0.9
}
```

### Loss Function Parameters

```python
loss_config = {
    "margin1": 1.0,
    "margin2": 0.5,
    "margin3": 0.0,
    "scale": 32  # Progressive training: 32 → 64
}
```

## Progressive Training Schedule

GhostFaceNet employs a two-phase progressive training approach:

### Phase 1: Easy Learning (Epochs 1-20)
- **ArcFace Scale**: 32
- **Learning Rate**: 0.1
- **Objective**: Learn basic face features and patterns

### Phase 2: Advanced Learning (Epochs 21-50)
- **ArcFace Scale**: 64
- **Learning Rate**: 0.01 (reduced)
- **Objective**: Fine-tune for subtle differences and edge cases

## Optimizer Selection: SGD vs Adam

### Why SGD with Momentum?

1. **Better Generalization**: SGD typically provides better generalization than adaptive optimizers
2. **Flat Minima Convergence**: SGD converges to flat minima which are more generalizable
3. **Stability**: More stable for non-convex landscapes like ArcFace
4. **Empirical Evidence**: Proven superior performance in face recognition tasks

### Recommended Optimizer Configuration

```python
optimizer = SGD(learning_rate=0.1, momentum=0.9)
```

## Hyperparameter Optimization Strategies

### Bayesian Optimization

Search space for key parameters:
- **Learning Rate**: [1e-4, 1e-1] log-scaled
- **Batch Size**: [16, 128] (powers of 2)
- **Scale**: [16, 128]
- **Margin**: [0.2, 0.8]

### Grid Search for Critical Parameters

```python
learning_rate: [0.01, 0.05, 0.1, 0.2]
batch_size: [32, 64, 128]
scale: [32, 64]
```

### Population Based Training (PBT)

- Evolution of hyperparameters during training
- Suitable for resource-intensive training scenarios

## Most Sensitive Parameters

1. **Learning Rate**: Most critical for convergence
2. **Scale (s) in ArcFace**: Affects margin sharpness
3. **Batch Size**: Influences convergence and generalization
4. **Margin (m)**: Controls intra/inter class distance

## Data Augmentation Techniques

Recommended augmentation strategies:
- Random horizontal flip
- Random brightness adjustment (±10%)
- Random contrast adjustment (±10%)
- Random saturation adjustment (±10%)
- Cutout with 20-40% area

## Monitoring and Validation

### Key Metrics to Track

- Training Loss
- Validation Accuracy
- LFW Accuracy
- AgeDB-30 Accuracy
- CFP-FP Accuracy
- Embedding Norm Distribution
- Gradient Norm

### Monitoring Techniques

1. **TensorBoard Logging**: Visualize loss, accuracy, and learning rate
2. **ROC Curves**: Evaluate embedding quality
3. **Similarity Distribution Plots**: Analyze separability
4. **Gradient Flow Analysis**: Detect vanishing/exploding gradients

## Configuration for Your .npz Dataset

Based on your dataset characteristics:
- Total Pairs: 7,581
- Unique Identities: 1,670
- Total Images: 15,051
- Quality Score Range: 0.44-0.80
- Mean Quality: ~0.635

### Recommended Configuration

```python
config = {
    "batch_size": 32,
    "learning_rate": 0.1,
    "epochs": 30,
    "optimizer": "SGD",
    "momentum": 0.9,
    "arcface_scale": 32,
    "progressive_training": True,
    "quality_threshold": 0.5,
    "embedding_dim": 512,
    "weight_decay": 5e-4,
    "data_augmentation": True,
    "early_stopping": {
        "patience": 10,
        "min_delta": 0.001
    }
}
```

## Troubleshooting Common Issues

### If Loss Doesn't Decrease
1. Reduce learning rate (0.1 → 0.01)
2. Check weight initialization
3. Verify data integrity

### If Overfitting Occurs
1. Add dropout (0.1-0.2)
2. Reduce model complexity
3. Increase data augmentation
4. Use early stopping

### If Underfitting
1. Increase learning rate
2. Add more epochs
3. Reduce regularization
4. Check data quality

## Scheduler Configuration

```python
scheduler = [
    {
        "loss": ArcfaceLoss(scale=32),
        "epoch": 1,
        "optimizer": SGD(learning_rate=0.1, momentum=0.9)
    },
    {
        "loss": ArcfaceLoss(scale=64),
        "epoch": 50
    }
]
```

## Best Practices

1. **Start with Proven Configurations**: Begin with hyperparameters that have shown good results
2. **Progressive Training**: Use two-phase training with increasing difficulty
3. **Quality Filtering**: Apply quality thresholds to filter low-quality samples
4. **Regular Monitoring**: Continuously monitor training metrics and adjust as needed
5. **Early Stopping**: Implement early stopping to prevent overfitting
6. **Data Augmentation**: Use appropriate augmentation to improve generalization

This documentation provides a comprehensive guide for training GhostFaceNet models with optimal configurations based on theoretical foundations and empirical evidence from the original paper and related research in face recognition.