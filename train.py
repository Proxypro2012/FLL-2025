"""
YOLOv11x Training Script for LiDAR Noise Filtering
Trains the model to detect objects and filter noise from LiDAR scans
"""

import torch
from ultralytics import YOLO
import yaml
from pathlib import Path
import argparse
from datetime import datetime
import json


class LiDARYOLOTrainer:
    """Trainer for YOLOv11x model on LiDAR data"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize trainer with configuration
        
        Args:
            config_path: Path to configuration YAML file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_config = self.config['model']
        self.train_config = self.config['training']
        self.data_config = self.config['data']
        
        # Set device
        self.device = self._get_device()
        print(f"Using device: {self.device}")
        
    def _get_device(self) -> str:
        """Determine the best available device"""
        device_config = self.train_config['device']
        
        if device_config == 'cuda' and torch.cuda.is_available():
            return 'cuda'
        elif device_config == 'mps' and torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def create_dataset_yaml(self) -> str:
        """
        Create dataset YAML file for YOLO training
        
        Returns:
            Path to created dataset YAML file
        """
        dataset_config = {
            'path': str(Path(self.data_config['processed_dir']).absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(self.config['classes']['names']),
            'names': self.config['classes']['names']
        }
        
        dataset_yaml_path = Path('data/dataset.yaml')
        dataset_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(dataset_yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        print(f"Dataset configuration saved to {dataset_yaml_path}")
        return str(dataset_yaml_path)
    
    def train(self, resume: bool = False, weights: str = None):
        """
        Train YOLOv11x model
        
        Args:
            resume: Whether to resume training from last checkpoint
            weights: Path to custom weights (optional)
        """
        # Create dataset YAML
        dataset_yaml = self.create_dataset_yaml()
        
        # Initialize model
        if resume:
            print("Resuming training from last checkpoint...")
            model = YOLO(str(Path(self.train_config['save_dir']) / 'weights' / 'last.pt'))
        elif weights:
            print(f"Loading weights from {weights}")
            model = YOLO(weights)
        else:
            model_name = self.model_config['name']
            if self.model_config['pretrained']:
                print(f"Loading pretrained {model_name} model...")
                model = YOLO(f'{model_name}.pt')
            else:
                print(f"Initializing {model_name} from scratch...")
                model = YOLO(f'{model_name}.yaml')
        
        # Training arguments
        train_args = {
            'data': dataset_yaml,
            'epochs': self.train_config['epochs'],
            'batch': self.train_config['batch_size'],
            'imgsz': self.train_config['image_size'],
            'device': self.device,
            'workers': self.train_config['workers'],
            'optimizer': self.train_config['optimizer'],
            'lr0': self.train_config['lr0'],
            'lrf': self.train_config['lrf'],
            'momentum': self.train_config['momentum'],
            'weight_decay': self.train_config['weight_decay'],
            'patience': self.train_config['patience'],
            'save_period': self.train_config['save_period'],
            'project': self.train_config['save_dir'],
            'name': f'lidar_noise_filter_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            'exist_ok': True,
            'pretrained': self.model_config['pretrained'],
            'verbose': True,
        }
        
        # Add augmentation settings
        if self.train_config['augment']:
            train_args['mosaic'] = self.train_config['mosaic']
            train_args['mixup'] = self.train_config['mixup']
        
        print("\n" + "="*50)
        print("Starting Training")
        print("="*50)
        print(f"Model: {self.model_config['name']}")
        print(f"Epochs: {self.train_config['epochs']}")
        print(f"Batch Size: {self.train_config['batch_size']}")
        print(f"Image Size: {self.train_config['image_size']}")
        print(f"Device: {self.device}")
        print(f"Classes: {self.config['classes']['names']}")
        print("="*50 + "\n")
        
        # Start training
        results = model.train(**train_args)
        
        print("\n" + "="*50)
        print("Training Completed!")
        print("="*50)
        
        # Save training results
        self._save_results(results, train_args['name'])
        
        return results
    
    def _save_results(self, results, experiment_name: str):
        """
        Save training results and metrics
        
        Args:
            results: Training results from YOLO
            experiment_name: Name of the experiment
        """
        results_dir = Path(self.train_config['save_dir']) / experiment_name
        
        # Save configuration used for this run
        config_save_path = results_dir / 'training_config.yaml'
        with open(config_save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        print(f"\nResults saved to: {results_dir}")
        print(f"Best weights: {results_dir / 'weights' / 'best.pt'}")
        print(f"Last weights: {results_dir / 'weights' / 'last.pt'}")
    
    def validate(self, weights_path: str):
        """
        Validate model on validation set
        
        Args:
            weights_path: Path to model weights
        """
        print(f"\nValidating model: {weights_path}")
        model = YOLO(weights_path)
        
        dataset_yaml = self.create_dataset_yaml()
        
        results = model.val(
            data=dataset_yaml,
            imgsz=self.train_config['image_size'],
            batch=self.train_config['batch_size'],
            device=self.device,
            verbose=True
        )
        
        print("\n" + "="*50)
        print("Validation Results")
        print("="*50)
        print(f"mAP50: {results.box.map50:.4f}")
        print(f"mAP50-95: {results.box.map:.4f}")
        print(f"Precision: {results.box.mp:.4f}")
        print(f"Recall: {results.box.mr:.4f}")
        print("="*50)
        
        return results
    
    def export_model(self, weights_path: str, format: str = 'onnx'):
        """
        Export model to different formats for deployment
        
        Args:
            weights_path: Path to model weights
            format: Export format (onnx, torchscript, tflite, etc.)
        """
        print(f"\nExporting model to {format} format...")
        model = YOLO(weights_path)
        
        export_path = model.export(format=format)
        print(f"Model exported to: {export_path}")
        
        return export_path


def main():
    parser = argparse.ArgumentParser(
        description='Train YOLOv11x for LiDAR noise filtering'
    )
    parser.add_argument(
        '--config', 
        type=str, 
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--resume', 
        action='store_true',
        help='Resume training from last checkpoint'
    )
    parser.add_argument(
        '--weights',
        type=str,
        default=None,
        help='Path to custom weights'
    )
    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='Only run validation'
    )
    parser.add_argument(
        '--export',
        type=str,
        choices=['onnx', 'torchscript', 'tflite', 'coreml'],
        help='Export model to specified format'
    )
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = LiDARYOLOTrainer(args.config)
    
    if args.validate_only:
        if not args.weights:
            print("Error: --weights required for validation")
            return
        trainer.validate(args.weights)
    elif args.export:
        if not args.weights:
            print("Error: --weights required for export")
            return
        trainer.export_model(args.weights, args.export)
    else:
        # Train model
        trainer.train(resume=args.resume, weights=args.weights)


if __name__ == "__main__":
    main()
