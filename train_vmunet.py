"""
Training script for VM-UNetV2
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
import random
from datetime import datetime
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

import importlib.util
vm_unet_spec = importlib.util.spec_from_file_location(
    "vm_unetv2", 
    os.path.join(BASE_DIR, "transformers_VM-UNetV2/__init__.py")
)
vm_unetv2 = importlib.util.module_from_spec(vm_unet_spec)
sys.modules['vm_unetv2'] = vm_unetv2
vm_unet_spec.loader.exec_module(vm_unetv2)

VMUNetV2 = vm_unetv2.VMUNetV2
vm_unet_v2_tiny = vm_unetv2.vm_unet_v2_tiny
vm_unet_v2_small = vm_unetv2.vm_unet_v2_small

from datasets.polyp_dataset import PolypDataset, get_transforms, create_dataloaders, get_data_info


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(log_dir, name='train'):
    """Create logger for training"""
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler = logging.FileHandler(os.path.join(log_dir, f'{name}.log'))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


class DiceLoss(nn.Module):
    """Dice Loss for segmentation"""
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class BceDiceLoss(nn.Module):
    """Combined BCE and Dice Loss"""
    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
    
    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def calculate_metrics(preds, targets, threshold=0.5):
    """Calculate segmentation metrics"""
    preds = (preds > threshold).float()
    
    tp = (preds * targets).sum()
    fp = (preds * (1 - targets)).sum()
    fn = ((1 - preds) * targets).sum()
    tn = ((1 - preds) * (1 - targets)).sum()
    
    accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    
    return {
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item(),
        'iou': iou.item()
    }


def train_one_epoch(model, loader, criterion, optimizer, device, logger):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    metrics = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'iou': 0}
    
    pbar = tqdm(loader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        with torch.no_grad():
            batch_metrics = calculate_metrics(torch.sigmoid(outputs), masks)
            for k, v in batch_metrics.items():
                metrics[k] += v
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(loader)
    avg_metrics = {k: v / len(loader) for k, v in metrics.items()}
    
    return avg_loss, avg_metrics


def validate(model, loader, criterion, device, logger):
    """Validate the model"""
    model.eval()
    total_loss = 0
    metrics = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'iou': 0}
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Validation'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            
            batch_metrics = calculate_metrics(torch.sigmoid(outputs), masks)
            for k, v in batch_metrics.items():
                metrics[k] += v
    
    avg_loss = total_loss / len(loader)
    avg_metrics = {k: v / len(loader) for k, v in metrics.items()}
    
    return avg_loss, avg_metrics


def test(model, loader, device, logger, save_dir=None):
    """Test the model and save predictions"""
    model.eval()
    metrics = {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'iou': 0}
    
    os.makedirs(save_dir, exist_ok=True)
    
    with torch.no_grad():
        for batch in tqdm(loader, desc='Testing'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            filenames = batch['filename']
            
            outputs = model(images)
            preds = torch.sigmoid(outputs)
            
            batch_metrics = calculate_metrics(preds, masks)
            for k, v in batch_metrics.items():
                metrics[k] += v
    
    avg_metrics = {k: v / len(loader) for k, v in metrics.items()}
    
    return avg_metrics


def main(args):
    set_seed(args.seed)
    
    work_dir = args.work_dir or f'outputs/vmunet_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.join(work_dir, 'checkpoints'), exist_ok=True)
    
    logger = get_logger(work_dir)
    logger.info(f'Working directory: {work_dir}')
    logger.info(f'Arguments: {args}')
    
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    data_info = get_data_info(args.data_path)
    logger.info(f'Dataset: {data_info["total_samples"]} samples')
    logger.info(f'Data path: {args.data_path}')
    
    logger.info('Creating dataloaders...')
    dataloaders = create_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        split_ratios=args.split_ratios,
        seed=args.seed,
    )
    
    train_loader = dataloaders['train']
    val_loader = dataloaders['val']
    test_loader = dataloaders['test']
    
    logger.info(f'Train: {len(train_loader.dataset)} samples, {len(train_loader)} batches')
    logger.info(f'Val: {len(val_loader.dataset)} samples, {len(val_loader)} batches')
    logger.info(f'Test: {len(test_loader.dataset)} samples, {len(test_loader)} batches')
    
    logger.info('Creating model...')
    if args.model == 'vm_unet_v2_tiny':
        model = vm_unet_v2_tiny(
            input_channels=3,
            num_classes=1,
            scan_type=args.scan_type,
        )
    elif args.model == 'vm_unet_v2_small':
        model = vm_unet_v2_small(
            input_channels=3,
            num_classes=1,
            scan_type=args.scan_type,
        )
    elif args.model == 'vm_unet_v2':
        model = VMUNetV2(
            input_channels=3,
            num_classes=1,
            scan_type=args.scan_type,
        )
    else:
        model = vm_unet_v2_tiny(input_channels=3, num_classes=1)
    
    if args.pretrained:
        logger.info(f'Loading pretrained weights from: {args.pretrained}')
        model.load_pretrained(args.pretrained)
    
    model = model.to(device)
    
    criterion = BceDiceLoss(bce_weight=args.bce_weight, dice_weight=args.dice_weight)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr_min,
    )
    
    best_iou = 0
    start_epoch = 0
    
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_iou = checkpoint.get('best_iou', 0)
        logger.info(f'Resumed from epoch {start_epoch}, best IOU: {best_iou:.4f}')
    
    logger.info('Starting training...')
    
    for epoch in range(start_epoch, args.epochs):
        logger.info(f'\nEpoch {epoch + 1}/{args.epochs}')
        
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, logger
        )
        
        logger.info(f'Train Loss: {train_loss:.4f}')
        logger.info(f'Train Metrics: {train_metrics}')
        
        val_loss, val_metrics = validate(model, val_loader, criterion, device, logger)
        
        logger.info(f'Val Loss: {val_loss:.4f}')
        logger.info(f'Val Metrics: {val_metrics}')
        
        scheduler.step()
        
        if val_metrics['iou'] > best_iou:
            best_iou = val_metrics['iou']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_iou': best_iou,
                'val_metrics': val_metrics,
            }, os.path.join(work_dir, 'checkpoints', 'best_model.pth'))
            logger.info(f'Saved best model with IOU: {best_iou:.4f}')
        
        if (epoch + 1) % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_metrics': val_metrics,
            }, os.path.join(work_dir, 'checkpoints', f'epoch_{epoch + 1}.pth'))
    
    logger.info('\nTraining completed!')
    logger.info(f'Best IOU: {best_iou:.4f}')
    
    logger.info('\nTesting with best model...')
    checkpoint = torch.load(os.path.join(work_dir, 'checkpoints', 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = test(model, test_loader, device, logger, 
                       save_dir=os.path.join(work_dir, 'test_results'))
    logger.info(f'Test Metrics: {test_metrics}')
    
    logger.info(f'\nAll results saved to: {work_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train VM-UNetV2')
    
    parser.add_argument('--data_path', type=str, 
                       default='./data/CVC-ClinicDB',
                       help='Path to data directory')
    parser.add_argument('--model', type=str, 
                       default='vm_unet_v2_tiny',
                       choices=['vm_unet_v2_tiny', 'vm_unet_v2_small', 'vm_unet_v2'],
                       help='Model type')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='Path to pretrained weights')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Initial learning rate')
    parser.add_argument('--lr_min', type=float, default=1e-6,
                       help='Minimum learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--bce_weight', type=float, default=1.0,
                       help='BCE loss weight')
    parser.add_argument('--dice_weight', type=float, default=1.0,
                       help='Dice loss weight')
    
    parser.add_argument('--image_size', type=int, default=256,
                       help='Input image size')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--split_ratios', type=float, nargs=3, 
                       default=[0.7, 0.15, 0.15],
                       help='Train/Val/Test split ratios')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    parser.add_argument('--scan_type', type=str, default='four_direction',
                       choices=['four_direction', 'default'],
                       help='SS2D scan type')
    
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU id')
    parser.add_argument('--work_dir', type=str, default=None,
                       help='Working directory')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    main(args)