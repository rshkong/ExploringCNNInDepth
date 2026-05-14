import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.tensorboard import SummaryWriter

from dataset import get_eval_loader
from models import build_model
from utils import seed_everything


def _load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        return ckpt
    return {'model_state_dict': ckpt}


def _resolve_run_id(exp, run_id):
    if run_id:
        return run_id

    root = Path('checkpoints') / exp
    if not root.exists():
        raise FileNotFoundError(f"No checkpoint directory found: {root}")
    runs = [p for p in root.iterdir() if p.is_dir() and (p / 'best.pth').exists()]
    if not runs:
        raise FileNotFoundError(f"No checkpoint runs found under {root}")
    return max(runs, key=lambda p: (p / 'best.pth').stat().st_mtime).name


def _plot_confusion_matrix(cm, class_names, title):
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(cm, cmap='Blues', xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _plot_history(history, exp):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, history['train_loss'], label='Train')
    ax1.plot(epochs, history['val_loss'], label='Val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()

    ax2.plot(epochs, history['train_acc'], label='Train')
    ax2.plot(epochs, history['val_acc'], label='Val')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curve')
    ax2.legend()

    fig.suptitle(exp)
    fig.tight_layout()
    return fig


def evaluate(config_path, run_id=None, split='val'):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    exp = config['experiment_name']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run_id = _resolve_run_id(exp, run_id)
    ckpt_path = Path('checkpoints') / exp / run_id / 'best.pth'
    checkpoint = _load_checkpoint(ckpt_path, device)

    if checkpoint.get('config'):
        config = checkpoint['config']
        exp = config['experiment_name']

    seed_everything(config.get('seed', 42),
                    deterministic=config.get('deterministic', True))

    eval_loader, num_classes, class_names = get_eval_loader(config, split)
    config['model']['num_classes'] = num_classes
    class_names = checkpoint.get('class_names') or class_names

    if config['model'].get('type') == 'transfer':
        config['model']['pretrained'] = False

    model = build_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()

    all_preds, all_labels = [], []
    criterion = nn.CrossEntropyLoss()
    total_loss, total = 0.0, 0
    with torch.no_grad():
        for inputs, labels in eval_loader:
            inputs = inputs.to(device)
            labels_device = labels.to(device)
            out = model(inputs)
            loss = criterion(out, labels_device)
            total_loss += loss.item() * inputs.size(0)
            total += labels.size(0)
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = 100.0 * (all_preds == all_labels).sum() / len(all_labels)
    avg_loss = total_loss / total
    print(f"\n{exp} / {run_id}  -  {split} Loss: {avg_loss:.4f}  "
          f"Accuracy: {acc:.2f}%\n")

    result_dir = Path('results') / exp / run_id / split
    result_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(Path('runs') / exp / run_id))

    # ---- confusion matrix ----
    labels = list(range(len(class_names)))
    cm = confusion_matrix(all_labels, all_preds, labels=labels)
    fig = _plot_confusion_matrix(
        cm, class_names,
        f'{exp} / {run_id} - {split} Confusion Matrix  (Acc {acc:.2f}%)')
    fig.savefig(result_dir / 'confusion_matrix.png', dpi=150)
    writer.add_figure(f'Evaluation/{split}_confusion_matrix', fig, 0)
    plt.close(fig)

    # ---- classification report ----
    report = classification_report(all_labels, all_preds, labels=labels,
                                   target_names=class_names, zero_division=0)
    print(report)
    writer.add_text(f'Evaluation/{split}_classification_report',
                    f'```\n{report}\n```', 0)
    with open(result_dir / 'classification_report.txt', 'w') as f:
        f.write(report)
    with open(result_dir / 'metrics.json', 'w') as f:
        json.dump({
            'experiment': exp,
            'run_id': run_id,
            'split': split,
            'loss': avg_loss,
            'accuracy': acc,
            'num_examples': int(len(all_labels)),
        }, f, indent=2)

    # ---- training curves ----
    hist_path = Path('checkpoints') / exp / run_id / 'history.json'
    history = checkpoint.get('history')
    if not history and os.path.exists(hist_path):
        with open(hist_path) as f:
            history = json.load(f)

    if history:
        fig = _plot_history(history, exp)
        fig.savefig(result_dir / 'training_curves.png', dpi=150)
        writer.add_figure('Evaluation/training_curves', fig, 0)
        plt.close(fig)

    writer.close()
    print(f"Results saved to {result_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--run-id', type=str, default=None,
                        help='Run id to evaluate. Defaults to the latest run.')
    parser.add_argument('--split', choices=['val', 'test'], default='val',
                        help='Evaluation split. Use test for the official test set.')
    args = parser.parse_args()
    evaluate(args.config, args.run_id, args.split)
