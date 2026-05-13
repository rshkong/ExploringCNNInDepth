import argparse
from datetime import datetime

import torch
import yaml

from dataset import get_dataloaders
from models import build_model
from trainer import Trainer
from utils import seed_everything


def main():
    parser = argparse.ArgumentParser(description='Train on Oxford-IIIT Pet Dataset')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config')
    parser.add_argument('--run-id', type=str, default=None,
                        help='Optional run id. Defaults to current timestamp.')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_id = args.run_id or datetime.now().strftime('%Y%m%d-%H%M%S')

    seed_everything(config.get('seed', 42),
                    deterministic=config.get('deterministic', True))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Experiment: {config['experiment_name']}")
    print(f"Run ID: {run_id}")
    print(f"Seed: {config.get('seed', 42)}")

    train_loader, val_loader, num_classes, class_names = get_dataloaders(config)
    print(f"Classes: {num_classes}  |  Train: {len(train_loader.dataset)}  |  Val: {len(val_loader.dataset)}")

    config['model']['num_classes'] = num_classes
    model = build_model(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,} total, {trainable:,} trainable")

    trainer = Trainer(model, train_loader, val_loader, config, device,
                      class_names, run_id)
    trainer.train()


if __name__ == '__main__':
    main()
