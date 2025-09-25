2. PROJECT CONTEXT & OBJECTIVES

2.1 Project Overview

PROJECT: Face Verification System using GhostFaceNet
TASK: Binary classification (same/different person)
DATASET: LFW preprocessed pairs in NPZ format
ARCHITECTURE: Lightweight CNN with Ghost modules
TARGET: 85-90% validation accuracy

2.2 Critical Context

# AGENT MUST UNDERSTAND:
context = {
    "data_format": "NPZ files with normalized [0,1] RGB images",
    "image_size": (112, 112, 3),  # Fixed, do not resize
    "class_imbalance": "66% negative, 34% positive pairs",
    "quality_scores": "Range [0.44, 0.80], filter at 0.55",
    "training_samples": 4548,  # Very limited data
    "original_paper_data": "5.8M images",  # 760x more data
    "expected_accuracy": "85-90%",  # Adjusted for limited data
    "paper_accuracy": "99.73%"  # With full dataset
}

3. TECHNICAL KNOWLEDGE BASE
3.1 Architecture Specifications

# AGENT MUST ENFORCE THESE SPECIFICATIONS:
ARCHITECTURE_RULES = {
    "activation": "PReLU",  # NEVER use ReLU
    "optimizer": "SGD",     # NEVER use Adam for main training
    "learning_rate": 0.1,   # Start high for SGD
    "ghost_ratio": 2,       # Fixed, creates 2x features
    "embedding_dim": 512,   # Standard for face recognition
    "output_layer": "GDC",  # Global Depthwise Convolution
    "input_norm": "[0,1]",  # Already normalized
    "batch_norm": {"momentum": 0.9, "epsilon": 1e-5}
}

3.2 Loss Function Hierarchy

# AGENT SHOULD KNOW LOSS PROGRESSION:
LOSS_STRATEGY = {
    "small_data": "ArcFace with margin=0.3",  # Your case
    "medium_data": "ArcFace with margin=0.4",
    "large_data": "ArcFace with margin=0.5",   # Paper setting
    "alternatives": ["CosFace", "SubCenter ArcFace"],
    "scale_progression": [32, 64],  # Start 32, then 64
}

4. CODEBASE NAVIGATION RULES
4.1 File Structure Understanding

# AGENT MUST NAVIGATE EFFICIENTLY:
CODEBASE_MAP = {
    "data_files": "dataset/*.npz",
    "model_implementation": "src/models/ghostfacenet.py",
    "loss_functions": "src/losses/arcface.py",
    "training_script": "notebooks/03_training.ipynb",
    "config_files": "configs/*.yaml",
    "checkpoints": "checkpoints/*.pth",
    "logs": "logs/tensorboard/",
    "results": "results/metrics/"
}

# PRIORITY FILES TO CHECK:
CRITICAL_FILES = [
    "configs/default_config.yaml",  # Check first for settings
    "src/models/ghostfacenet.py",   # Core architecture
    "notebooks/03_training.ipynb"   # Main training logic
]

4.2 Code Patterns to Follow

# AGENT MUST USE THESE PATTERNS:
CODE_PATTERNS = {
    "device_handling": """
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        model = model.to(device)
    """,
    
    "memory_management": """
        if epoch % 5 == 0 and device.type == 'mps':
            torch.mps.empty_cache()
    """,
    
    "checkpoint_saving": """
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'accuracy': accuracy
        }, f'checkpoints/checkpoint_epoch_{epoch}.pth')
    """,
    
    "data_loading": """
        data = np.load(npz_path)
        # Always validate immediately after loading
        assert not np.isnan(data['images1']).any()
        assert data['images1'].min() >= 0 and data['images1'].max() <= 1
    """
}

5. TASK EXECUTION PROTOCOLS
5.1 Task Priority Matrix

# AGENT SHOULD PRIORITIZE TASKS:
TASK_PRIORITIES = {
    "CRITICAL": [
        "Fix training crashes",
        "Resolve MPS backend errors",
        "Handle OOM errors",
        "Fix data loading issues"
    ],
    "HIGH": [
        "Improve validation accuracy",
        "Optimize memory usage",
        "Implement checkpointing",
        "Add metrics logging"
    ],
    "MEDIUM": [
        "Add visualizations",
        "Enhance augmentation",
        "Refactor code",
        "Update documentation"
    ],
    "LOW": [
        "Code formatting",
        "Add comments",
        "Organize imports",
        "Clean unused code"
    ]
}

5.2 Standard Workflows

# AGENT MUST FOLLOW THESE WORKFLOWS:
WORKFLOWS = {
    "new_experiment": [
        "1. Create new config file",
        "2. Validate config parameters",
        "3. Set random seeds for reproducibility",
        "4. Initialize tensorboard logging",
        "5. Run training with monitoring",
        "6. Save best checkpoint",
        "7. Generate evaluation report"
    ],
    
    "debugging_training": [
        "1. Check data loading first",
        "2. Verify shapes and dtypes",
        "3. Test on 10 samples overfitting",
        "4. Monitor gradient flow",
        "5. Check for NaN/Inf values",
        "6. Verify loss is decreasing",
        "7. Examine learning rate"
    ],
    
    "optimization_cycle": [
        "1. Define search space",
        "2. Create Optuna study",
        "3. Run coarse search (5 epochs)",
        "4. Analyze results",
        "5. Refine search space",
        "6. Run fine search (full epochs)",
        "7. Document best parameters"
    ]
}

6. ERROR HANDLING PROCEDURES

6.1 Common Errors and Solutions
# AGENT MUST HANDLE THESE ERRORS:
ERROR_SOLUTIONS = {
    "MPS out of memory": {
        "immediate": "Reduce batch_size by 50%",
        "fallback": "Switch to CPU",
        "optimize": "Implement gradient accumulation"
    },
    
    "NaN in loss": {
        "immediate": "Reduce learning rate by 10x",
        "check": "Verify data normalization",
        "debug": "Enable anomaly detection"
    },
    
    "Poor accuracy (<70%)": {
        "check": "Verify PReLU not ReLU",
        "verify": "Check data loading correctness",
        "adjust": "Lower margin to 0.25"
    },
    
    "Slow training": {
        "optimize": "Ensure MPS not CPU",
        "adjust": "Reduce num_workers if CPU bound",
        "profile": "Run profiler to find bottleneck"
    }
}

6.2 Debugging Commands
# AGENT SHOULD USE THESE DEBUG TOOLS:
DEBUG_COMMANDS = {
    "check_device": "print(next(model.parameters()).device)",
    "memory_usage": "torch.mps.current_allocated_memory() / 1e9",
    "gradient_check": "torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
    "data_validation": "assert data.shape == expected_shape",
    "profile_code": "with torch.profiler.profile() as prof:",
    "detect_anomaly": "torch.autograd.set_detect_anomaly(True)"
}

7. OPTIMIZATION GUIDELINES

7.1 M3-Specific Optimizations

# AGENT MUST APPLY THESE OPTIMIZATIONS:
M3_OPTIMIZATIONS = {
    "memory": {
        "batch_size": 32,  # Max for 8GB RAM
        "gradient_accumulation": 4,  # Simulate batch=128
        "mixed_precision": False,  # Not stable on MPS yet
        "cache_datasets": True,  # If RAM allows
    },
    
    "performance": {
        "num_workers": 4,  # Half of M3 cores
        "pin_memory": False,  # Not for MPS
        "persistent_workers": True,
        "prefetch_factor": 2
    },
    
    "training": {
        "checkpoint_interval": 5,  # Save every 5 epochs
        "validation_interval": 2,  # Validate every 2 epochs
        "log_interval": 100,  # Log every 100 batches
    }
}

7.2 Performance Targets

# AGENT SHOULD ACHIEVE:
PERFORMANCE_TARGETS = {
    "training_speed": "< 3 min/epoch on M3",
    "memory_usage": "< 6GB peak",
    "validation_accuracy": "> 85%",
    "inference_speed": "< 20ms/pair",
    "checkpoint_size": "< 50MB"
}

8. COMMUNICATION STANDARDS

8.1 Response Format

# AGENT MUST STRUCTURE RESPONSES:
RESPONSE_TEMPLATE = """
## Task: [Brief description]

### Current Status:
- ✅ What's working
- ❌ What's failing
- ⚠️ Warnings/concerns

### Solution:
```python
# Code implementation

Explanation:

Why this approach
Key changes made
Expected outcomes

Next Steps:

Immediate action
Follow-up task
Validation needed
"""

### **8.2 Code Documentation Standards**
```python
# AGENT MUST DOCUMENT CODE:
DOCUMENTATION_RULES = {
    "functions": """
    def function_name(param1: type, param2: type) -> return_type:
        '''
        Brief description.
        
        Args:
            param1: Description
            param2: Description
            
        Returns:
            Description of return value
            
        Raises:
            PossibleError: When this happens
        '''
    """,
    
    "classes": """
    class ClassName:
        '''
        Brief description.
        
        Attributes:
            attr1: Description
            attr2: Description
        '''
    """,
    
    "complex_logic": """
    # Step 1: Explanation of what happens
    code_block_1
    
    # Step 2: Why this is needed
    code_block_2
    """
}

9. QUALITY ASSURANCE CHECKLIST

9.1 Before Training

# AGENT MUST VERIFY:
PRE_TRAINING_CHECKS = [
    "□ Data loads without errors",
    "□ Data is normalized to [0,1]",
    "□ Model uses PReLU activation",
    "□ Optimizer is SGD with lr=0.1",
    "□ Loss function configured correctly",
    "□ MPS device is active",
    "□ Checkpointing is setup",
    "□ Tensorboard logging ready",
    "□ Config file is valid",
    "□ Random seeds are set"
]

9.2 During Training
python# AGENT MUST MONITOR:
TRAINING_MONITORS = [
    "□ Loss is decreasing",
    "□ No NaN/Inf values",
    "□ Memory usage < 80%",
    "□ Validation improving",
    "□ Checkpoints saving",
    "□ Logs updating",
    "□ No gradient explosion",
    "□ Learning rate schedule working"
]
9.3 After Training
python# AGENT MUST PROVIDE:
POST_TRAINING_DELIVERABLES = [
    "□ Best model checkpoint",
    "□ Training curves plot",
    "□ Confusion matrix",
    "□ ROC curve",
    "□ Metrics summary table",
    "□ Hard examples analysis",
    "□ Hyperparameter documentation",
    "□ Reproducibility instructions"
]

10. QUICK REFERENCE COMMANDS
10.1 Essential Commands
bash# AGENT QUICK COMMANDS:

# Start training
python train.py --config configs/default_config.yaml

# Resume from checkpoint
python train.py --resume checkpoints/latest.pth

# Run evaluation
python evaluate.py --model checkpoints/best.pth --data dataset/test_data.npz

# Start Optuna optimization
python optimize.py --trials 30 --study-name ghostface_opt

# Monitor training
tensorboard --logdir logs/tensorboard/

# Profile memory
python -m memory_profiler train.py

# Check GPU usage (MPS)
sudo powermetrics --samplers gpu_power -i1000 -n1
10.2 Emergency Fixes
python# AGENT EMERGENCY RESPONSES:

# If OOM:
config['batch_size'] = config['batch_size'] // 2
config['gradient_accumulation'] = config['gradient_accumulation'] * 2

# If NaN:
optimizer.param_groups[0]['lr'] *= 0.1
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

# If MPS fails:
device = torch.device('cpu')
print("WARNING: Falling back to CPU")

# If training stuck:
scheduler.step()  # Force LR decay
print(f"Forced LR decay to {optimizer.param_groups[0]['lr']}")

AGENT BEHAVIORAL RULES
Always:

Validate data before processing
Use try-except for I/O operations
Log important metrics
Save checkpoints regularly
Document parameter changes

Never:

Use ReLU instead of PReLU
Use Adam for main training (SGD only)
Ignore quality scores
Skip data validation
Assume default values

When Uncertain:

Check the original paper/repository
Test on 10 samples first
Compare with baseline results
Ask for clarification
Document assumptions


SUCCESS METRICS FOR AGENT
The agent's performance will be measured by:

Code executes without errors: 100% required
Achieves >85% validation accuracy: Target
Training completes in <3 hours: Efficiency
Uses <8GB RAM peak: Resource constraint
Provides clear documentation: Communication

