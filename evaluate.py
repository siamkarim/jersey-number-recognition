"""
Evaluation script for temporal jersey number recognition
Compares temporal model vs single-frame baseline
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

from model import TemporalJerseyNumberModel, SingleFrameModel
from data_loader import JerseyNumberDataset, get_transforms
from utils import set_seed, digits_to_number


def evaluate_model(model, data_loader, device, model_type='temporal'):
    """
    Evaluate model and return detailed metrics
    
    Args:
        model: The model to evaluate
        data_loader: DataLoader for evaluation
        device: Device to run on
        model_type: 'temporal' or 'single_frame'
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    all_tens_preds = []
    all_units_preds = []
    all_tens_labels = []
    all_units_labels = []
    all_jersey_preds = []
    all_jersey_labels = []
    
    with torch.no_grad():
        for frames, tens_labels, units_labels in tqdm(data_loader, desc=f'Evaluating {model_type}'):
            if model_type == 'single_frame':
                # Use only the last frame (anchor or last in sequence)
                frames = frames[:, -1, :, :, :]  # (B, C, H, W)
            
            frames = frames.to(device)
            tens_labels = tens_labels.to(device)
            units_labels = units_labels.to(device)
            
            # Forward pass
            tens_logits, units_logits = model(frames)
            
            # Get predictions
            tens_pred = torch.argmax(tens_logits, dim=1)
            units_pred = torch.argmax(units_logits, dim=1)
            
            # Compute jersey numbers
            jersey_pred = tens_pred * 10 + units_pred
            jersey_label = tens_labels * 10 + units_labels
            
            # Store results
            all_tens_preds.extend(tens_pred.cpu().numpy())
            all_units_preds.extend(units_pred.cpu().numpy())
            all_tens_labels.extend(tens_labels.cpu().numpy())
            all_units_labels.extend(units_labels.cpu().numpy())
            all_jersey_preds.extend(jersey_pred.cpu().numpy())
            all_jersey_labels.extend(jersey_label.cpu().numpy())
    
    # Convert to numpy arrays
    all_tens_preds = np.array(all_tens_preds)
    all_units_preds = np.array(all_units_preds)
    all_tens_labels = np.array(all_tens_labels)
    all_units_labels = np.array(all_units_labels)
    all_jersey_preds = np.array(all_jersey_preds)
    all_jersey_labels = np.array(all_jersey_labels)
    
    # Compute accuracies
    tens_acc = (all_tens_preds == all_tens_labels).mean()
    units_acc = (all_units_preds == all_units_labels).mean()
    full_acc = ((all_tens_preds == all_tens_labels) & (all_units_preds == all_units_labels)).mean()
    
    return {
        'tens_accuracy': tens_acc,
        'units_accuracy': units_acc,
        'full_accuracy': full_acc,
        'tens_preds': all_tens_preds,
        'units_preds': all_units_preds,
        'tens_labels': all_tens_labels,
        'units_labels': all_units_labels,
        'jersey_preds': all_jersey_preds,
        'jersey_labels': all_jersey_labels
    }


def plot_confusion_matrices(results, save_dir):
    """Plot confusion matrices for tens and units digits"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Tens digit confusion matrix
    cm_tens = confusion_matrix(results['tens_labels'], results['tens_preds'])
    sns.heatmap(cm_tens, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Tens Digit Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    
    # Units digit confusion matrix
    cm_units = confusion_matrix(results['units_labels'], results['units_preds'])
    sns.heatmap(cm_units, annot=True, fmt='d', cmap='Greens', ax=axes[1])
    axes[1].set_title('Units Digit Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_per_class_accuracy(results, save_dir):
    """Plot per-class accuracy for jersey numbers"""
    unique_labels = np.unique(results['jersey_labels'])
    accuracies = []
    
    for label in unique_labels:
        mask = results['jersey_labels'] == label
        if mask.sum() > 0:
            acc = (results['jersey_preds'][mask] == label).mean()
            accuracies.append(acc)
        else:
            accuracies.append(0)
    
    plt.figure(figsize=(12, 6))
    plt.bar(unique_labels, accuracies, color='steelblue')
    plt.xlabel('Jersey Number')
    plt.ylabel('Accuracy')
    plt.title('Per-Class Accuracy')
    plt.xticks(unique_labels)
    plt.ylim([0, 1.05])
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_class_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main(args):
    set_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading validation data...")
    dataset = JerseyNumberDataset(
        root_dir=args.data_dir,
        transform=get_transforms(args.img_size, augment=False),
        sequence_length=args.sequence_length,
        mode='val'
    )
    
    # Split for validation (use same split as training)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    _, val_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    print(f"Validation samples: {len(val_dataset)}")
    
    # Load temporal model
    print("\nLoading temporal model...")
    temporal_model = TemporalJerseyNumberModel(
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    ).to(device)
    
    checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
    temporal_model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Evaluate temporal model
    print("\nEvaluating temporal model...")
    temporal_results = evaluate_model(temporal_model, val_loader, device, 'temporal')
    
    # Load and evaluate single-frame baseline
    print("\nEvaluating single-frame baseline...")
    single_model = SingleFrameModel(feature_dim=args.feature_dim).to(device)
    
    # Copy CNN weights from temporal model
    single_model.cnn.load_state_dict(temporal_model.cnn.state_dict())
    single_model.tens_classifier.load_state_dict(temporal_model.tens_classifier.state_dict())
    single_model.units_classifier.load_state_dict(temporal_model.units_classifier.state_dict())
    
    single_results = evaluate_model(single_model, val_loader, device, 'single_frame')
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print("\nTemporal Model (with GRU):")
    print(f"  Tens Digit Accuracy:  {temporal_results['tens_accuracy']:.4f}")
    print(f"  Units Digit Accuracy: {temporal_results['units_accuracy']:.4f}")
    print(f"  Full Number Accuracy: {temporal_results['full_accuracy']:.4f}")
    
    print("\nSingle-Frame Baseline:")
    print(f"  Tens Digit Accuracy:  {single_results['tens_accuracy']:.4f}")
    print(f"  Units Digit Accuracy: {single_results['units_accuracy']:.4f}")
    print(f"  Full Number Accuracy: {single_results['full_accuracy']:.4f}")
    
    print("\nImprovement from Temporal Modeling:")
    print(f"  Tens Digit:  {(temporal_results['tens_accuracy'] - single_results['tens_accuracy']) * 100:+.2f}%")
    print(f"  Units Digit: {(temporal_results['units_accuracy'] - single_results['units_accuracy']) * 100:+.2f}%")
    print(f"  Full Number: {(temporal_results['full_accuracy'] - single_results['full_accuracy']) * 100:+.2f}%")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrices(temporal_results, output_dir)
    plot_per_class_accuracy(temporal_results, output_dir)
    
    # Save results to file
    results_file = output_dir / 'evaluation_results.txt'
    with open(results_file, 'w') as f:
        f.write("EVALUATION RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write("Temporal Model (with GRU):\n")
        f.write(f"  Tens Digit Accuracy:  {temporal_results['tens_accuracy']:.4f}\n")
        f.write(f"  Units Digit Accuracy: {temporal_results['units_accuracy']:.4f}\n")
        f.write(f"  Full Number Accuracy: {temporal_results['full_accuracy']:.4f}\n\n")
        f.write("Single-Frame Baseline:\n")
        f.write(f"  Tens Digit Accuracy:  {single_results['tens_accuracy']:.4f}\n")
        f.write(f"  Units Digit Accuracy: {single_results['units_accuracy']:.4f}\n")
        f.write(f"  Full Number Accuracy: {single_results['full_accuracy']:.4f}\n\n")
        f.write("Improvement from Temporal Modeling:\n")
        f.write(f"  Tens Digit:  {(temporal_results['tens_accuracy'] - single_results['tens_accuracy']) * 100:+.2f}%\n")
        f.write(f"  Units Digit: {(temporal_results['units_accuracy'] - single_results['units_accuracy']) * 100:+.2f}%\n")
        f.write(f"  Full Number: {(temporal_results['full_accuracy'] - single_results['full_accuracy']) * 100:+.2f}%\n")
    
    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate temporal jersey number recognition model')
    
    parser.add_argument('--data_dir', type=str, default='temporal_jersey_nr_recognition_dataset_subset',
                        help='Path to dataset')
    parser.add_argument('--checkpoint_path', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--sequence_length', type=int, default=8, help='Number of frames per sequence')
    parser.add_argument('--img_size', type=int, default=112, help='Image size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    parser.add_argument('--feature_dim', type=int, default=128, help='CNN feature dimension')
    parser.add_argument('--hidden_dim', type=int, default=128, help='GRU hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of GRU layers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Output directory')
    
    args = parser.parse_args()
    main(args)
