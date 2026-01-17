"""
Training script for temporal jersey number recognition
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import argparse
from pathlib import Path

from model import TemporalJerseyNumberModel
from data_loader import create_data_loaders
from utils import set_seed, AverageMeter, count_parameters


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    tens_acc = AverageMeter()
    units_acc = AverageMeter()
    full_acc = AverageMeter()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    
    for frames, tens_labels, units_labels in pbar:
        frames = frames.to(device)
        tens_labels = tens_labels.to(device)
        units_labels = units_labels.to(device)
        
        # Forward pass
        tens_logits, units_logits = model(frames)
        
        # Compute loss (sum of both digit losses)
        loss_tens = criterion(tens_logits, tens_labels)
        loss_units = criterion(units_logits, units_labels)
        loss = loss_tens + loss_units
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Compute accuracy
        tens_pred = torch.argmax(tens_logits, dim=1)
        units_pred = torch.argmax(units_logits, dim=1)
        
        tens_correct = (tens_pred == tens_labels).float().mean().item()
        units_correct = (units_pred == units_labels).float().mean().item()
        full_correct = ((tens_pred == tens_labels) & (units_pred == units_labels)).float().mean().item()
        
        # Update metrics
        losses.update(loss.item(), frames.size(0))
        tens_acc.update(tens_correct, frames.size(0))
        units_acc.update(units_correct, frames.size(0))
        full_acc.update(full_correct, frames.size(0))
        
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'tens_acc': f'{tens_acc.avg:.4f}',
            'units_acc': f'{units_acc.avg:.4f}',
            'full_acc': f'{full_acc.avg:.4f}'
        })
    
    return losses.avg, tens_acc.avg, units_acc.avg, full_acc.avg


def validate(model, val_loader, criterion, device, epoch):
    """Validate the model"""
    model.eval()
    
    losses = AverageMeter()
    tens_acc = AverageMeter()
    units_acc = AverageMeter()
    full_acc = AverageMeter()
    
    pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
    
    with torch.no_grad():
        for frames, tens_labels, units_labels in pbar:
            frames = frames.to(device)
            tens_labels = tens_labels.to(device)
            units_labels = units_labels.to(device)
            
            # Forward pass
            tens_logits, units_logits = model(frames)
            
            # Compute loss
            loss_tens = criterion(tens_logits, tens_labels)
            loss_units = criterion(units_logits, units_labels)
            loss = loss_tens + loss_units
            
            # Compute accuracy
            tens_pred = torch.argmax(tens_logits, dim=1)
            units_pred = torch.argmax(units_logits, dim=1)
            
            tens_correct = (tens_pred == tens_labels).float().mean().item()
            units_correct = (units_pred == units_labels).float().mean().item()
            full_correct = ((tens_pred == tens_labels) & (units_pred == units_labels)).float().mean().item()
            
            # Update metrics
            losses.update(loss.item(), frames.size(0))
            tens_acc.update(tens_correct, frames.size(0))
            units_acc.update(units_correct, frames.size(0))
            full_acc.update(full_correct, frames.size(0))
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'tens_acc': f'{tens_acc.avg:.4f}',
                'units_acc': f'{units_acc.avg:.4f}',
                'full_acc': f'{full_acc.avg:.4f}'
            })
    
    return losses.avg, tens_acc.avg, units_acc.avg, full_acc.avg


def main(args):
    # Set random seed
    set_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    print("Loading data...")
    train_loader, val_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        img_size=args.img_size,
        train_split=args.train_split,
        num_workers=args.num_workers
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    print("Creating model...")
    model = TemporalJerseyNumberModel(
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    ).to(device)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    
    # Tensorboard
    writer = SummaryWriter(log_dir=args.log_dir)
    
    # Training loop
    best_acc = 0.0
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_tens_acc, train_units_acc, train_full_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_tens_acc, val_units_acc, val_full_acc = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Log to tensorboard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train_tens', train_tens_acc, epoch)
        writer.add_scalar('Accuracy/train_units', train_units_acc, epoch)
        writer.add_scalar('Accuracy/train_full', train_full_acc, epoch)
        writer.add_scalar('Accuracy/val_tens', val_tens_acc, epoch)
        writer.add_scalar('Accuracy/val_units', val_units_acc, epoch)
        writer.add_scalar('Accuracy/val_full', val_full_acc, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Scheduler step
        scheduler.step(val_full_acc)
        
        # Save best model
        if val_full_acc > best_acc:
            best_acc = val_full_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'args': args
            }, os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print(f"✓ Saved best model with accuracy: {best_acc:.4f}")
        
        # Save checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'args': args
            }, os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'))
    
    writer.close()
    print(f"\nTraining completed! Best validation accuracy: {best_acc:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train temporal jersey number recognition model')
    
    # Data
    parser.add_argument('--data_dir', type=str, default='temporal_jersey_nr_recognition_dataset_subset',
                        help='Path to dataset')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--sequence_length', type=int, default=8, help='Number of frames per sequence')
    parser.add_argument('--img_size', type=int, default=112, help='Image size')
    parser.add_argument('--train_split', type=float, default=0.8, help='Train/val split ratio')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    
    # Model
    parser.add_argument('--feature_dim', type=int, default=128, help='CNN feature dimension')
    parser.add_argument('--hidden_dim', type=int, default=128, help='GRU hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of GRU layers')
    
    # Training
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Logging
    parser.add_argument('--log_dir', type=str, default='logs', help='Tensorboard log directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--save_every', type=int, default=10, help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    # Create directories
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    main(args)
