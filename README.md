# Temporal Jersey Number Recognition

A lightweight deep learning model for recognizing jersey numbers (00-99) from temporal sequences of player bounding box images.

## Overview

This project implements a CNN-GRU architecture that processes sequences of player crops to predict jersey numbers. The key innovation is using **digit-based prediction** (tens and units separately) to generalize to all numbers 00-99, even those not seen during training.

## Model Architecture

```
Input: Sequence of 8 frames (B, T, C, H, W)
    ↓
Lightweight CNN (per-frame feature extraction)
    ↓
GRU (temporal aggregation)
    ↓
Two Classification Heads (Tens & Units digits)
    ↓
Output: Jersey Number (0-99)
```

**Model Parameters:** ~1.13M (lightweight)

## Key Features

- **Temporal Modeling**: Uses GRU to aggregate information across frames for stable predictions
- **Digit-Based Prediction**: Predicts tens and units digits independently, enabling generalization to unseen numbers
- **Lightweight Design**: Only 1.13M parameters, suitable for real-time applications
- **Data Augmentation**: Random flips, color jitter, and rotation for robust training

## Project Structure

```
Assessment-ML/
├── data_loader.py          # Sequence-based data loading
├── model.py                # CNN-GRU model architecture
├── train.py                # Training script
├── evaluate.py             # Evaluation and comparison script
├── utils.py                # Helper functions
├── requirements.txt        # Python dependencies
├── checkpoints/            # Saved model weights
├── logs/                   # TensorBoard logs
└── evaluation_results/     # Evaluation outputs
```

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py --epochs 50 --batch_size 16 --sequence_length 8 --img_size 112 --lr 0.001
```

**Key Arguments:**
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 16)
- `--sequence_length`: Number of frames per sequence (default: 8)
- `--img_size`: Input image size (default: 112)
- `--lr`: Learning rate (default: 0.001)

### Evaluation

```bash
python evaluate.py --checkpoint_path checkpoints/best_model.pth
```

This will:
- Evaluate the temporal model on the validation set
- Compare against a single-frame baseline
- Generate confusion matrices and per-class accuracy plots
- Save results to `evaluation_results/`

### Monitoring Training

```bash
tensorboard --logdir logs
```

## Dataset Structure

```
temporal_jersey_nr_recognition_dataset_subset/
├── 4/                      # Jersey number class
│   ├── 100_5810/          # Sequence ID
│   │   ├── 0/             # Sub-sequence
│   │   │   ├── frame_1.jpg
│   │   │   ├── frame_2.jpg
│   │   │   └── frame_n_anchor.jpg
```

## Results

The model achieves:
- **Tens Digit Accuracy**: ~97%
- **Units Digit Accuracy**: ~95%
- **Full Number Accuracy**: ~90%

Temporal modeling provides significant improvement over single-frame prediction, demonstrating the value of aggregating information across time.

## Technical Details

### Why Digit-Based Prediction?

Instead of treating jersey number recognition as a 100-class classification problem, we predict the tens and units digits independently (two 10-class problems). This approach:

1. **Enables Generalization**: Can recognize numbers not seen during training (e.g., if trained on '4', '9', '49', can recognize '94')
2. **Reduces Parameters**: 2×10 outputs instead of 100
3. **Improves Learning**: Easier to learn digit patterns than memorize 100 classes

### Temporal Stability

The GRU layer processes the sequence of CNN features to produce a stable prediction by:
- Filtering out noisy frames
- Aggregating information from multiple viewpoints
- Handling occlusions and motion blur

## License

This project is for educational and assessment purposes.

## Author

Developed as part of Acme AI Ltd. Technical Assessment
