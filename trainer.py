import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import yaml
from sklearn.metrics import confusion_matrix


class Trainer:
    def __init__(self, model, train_loader, val_loader, config, device,
                 class_names=None, run_id=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.class_names = list(class_names or [])
        self.run_id = run_id or 'default'

        t_cfg = config['training']
        self.epochs = t_cfg['epochs']
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._make_optimizer(t_cfg['optimizer'])
        self.scheduler = self._make_scheduler(t_cfg.get('scheduler'))
        self.ft_cfg = t_cfg.get('fine_tune', {})

        exp = config['experiment_name']
        self.log_dir = os.path.join('runs', exp, self.run_id)
        self.checkpoint_dir = os.path.join('checkpoints', exp, self.run_id)
        self.writer = SummaryWriter(log_dir=self.log_dir)

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.save_path = os.path.join(self.checkpoint_dir, 'best.pth')
        self.history_path = os.path.join(self.checkpoint_dir, 'history.json')
        self.config_path = os.path.join(self.checkpoint_dir, 'config.yaml')
        self.best_val_acc = 0.0
        self.history = {'train_loss': [], 'val_loss': [],
                        'train_acc': [], 'val_acc': [], 'lr': []}
        self._log_experiment_start()

    def _log_experiment_start(self):
        cfg_text = yaml.safe_dump(self.config, sort_keys=False)
        with open(self.config_path, 'w') as f:
            f.write(cfg_text)

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters()
                               if p.requires_grad)
        self.writer.add_text('Config/yaml', f'```yaml\n{cfg_text}\n```', 0)
        self.writer.add_text('Model/summary', f'```\n{self.model}\n```', 0)
        self.writer.add_text('Run/id', self.run_id, 0)
        self.writer.add_text('Params/total', str(total_params), 0)
        self.writer.add_text('Params/trainable', str(trainable_params), 0)

    # ---- optimizer / scheduler factories ----

    def _trainable_params(self):
        return filter(lambda p: p.requires_grad, self.model.parameters())

    def _make_optimizer(self, cfg):
        p = self._trainable_params()
        lr, wd = cfg['lr'], cfg.get('weight_decay', 0)
        if cfg['type'] == 'Adam':
            return torch.optim.Adam(p, lr=lr, weight_decay=wd)
        if cfg['type'] == 'AdamW':
            return torch.optim.AdamW(p, lr=lr, weight_decay=wd)
        if cfg['type'] == 'SGD':
            return torch.optim.SGD(p, lr=lr, momentum=cfg.get('momentum', 0.9),
                                   nesterov=cfg.get('nesterov', False),
                                   weight_decay=wd)
        raise ValueError(f"Unknown optimizer: {cfg['type']}")

    def _make_scheduler(self, cfg):
        if not cfg:
            return None
        t = cfg['type']
        if t == 'StepLR':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=cfg['step_size'], gamma=cfg['gamma'])
        if t == 'CosineAnnealingLR':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg['T_max'])
        if t == 'ReduceLROnPlateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, patience=cfg.get('patience', 5))
        raise ValueError(f"Unknown scheduler: {t}")

    # ---- fine-tune unfreeze ----

    def _maybe_unfreeze(self, epoch):
        start_epoch = self.ft_cfg.get('start_epoch')
        if not self.ft_cfg.get('enabled') or epoch + 1 != start_epoch:
            return
        for p in self.model.parameters():
            p.requires_grad = True
        opt_cfg = dict(self.config['training']['optimizer'])
        opt_cfg['lr'] = self.ft_cfg['lr']
        self.optimizer = self._make_optimizer(opt_cfg)
        self.scheduler = self._make_scheduler(self.config['training'].get('scheduler'))
        trainable_params = sum(p.numel() for p in self.model.parameters()
                               if p.requires_grad)
        self.writer.add_scalar('Params/trainable', trainable_params, epoch)
        print(f"[Epoch {epoch + 1}] Backbone unfrozen, lr -> {self.ft_cfg['lr']}")

    # ---- single epoch ----

    def _run_epoch(self, loader, train=True, collect_preds=False):
        self.model.train() if train else self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        preds, labels_all = [], []

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                if train:
                    self.optimizer.zero_grad()
                out = self.model(inputs)
                loss = self.criterion(out, labels)
                if train:
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item() * inputs.size(0)
                predicted = out.argmax(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)
                if collect_preds:
                    preds.extend(predicted.detach().cpu().tolist())
                    labels_all.extend(labels.detach().cpu().tolist())

        return total_loss / total, 100.0 * correct / total, preds, labels_all

    def _log_confusion_matrix(self, preds, labels, epoch, tag='Confusion Matrix/val'):
        if not self.class_names or not labels:
            return
        cm = confusion_matrix(labels, preds, labels=list(range(len(self.class_names))))
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm, cmap='Blues', xticklabels=self.class_names,
                    yticklabels=self.class_names, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'Validation confusion matrix - epoch {epoch + 1}')
        fig.tight_layout()
        self.writer.add_figure(tag, fig, epoch)
        plt.close(fig)

    def _save_checkpoint(self, epoch, val_acc):
        payload = {
            'epoch': epoch + 1,
            'best_val_acc': val_acc,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict()
            if self.scheduler else None,
            'config': self.config,
            'class_names': self.class_names,
            'history': self.history,
            'run_id': self.run_id,
        }
        torch.save(payload, self.save_path)

    # ---- main loop ----

    def train(self):
        for epoch in range(self.epochs):
            self._maybe_unfreeze(epoch)

            t_loss, t_acc, _, _ = self._run_epoch(self.train_loader, train=True)
            v_loss, v_acc, v_preds, v_labels = self._run_epoch(
                self.val_loader, train=False, collect_preds=True)
            lr = self.optimizer.param_groups[0]['lr']

            self.writer.add_scalars('Loss', {'train': t_loss, 'val': v_loss}, epoch)
            self.writer.add_scalars('Accuracy', {'train': t_acc, 'val': v_acc}, epoch)
            self.writer.add_scalar('LR', lr, epoch)
            self._log_confusion_matrix(v_preds, v_labels, epoch)

            self.history['train_loss'].append(t_loss)
            self.history['val_loss'].append(v_loss)
            self.history['train_acc'].append(t_acc)
            self.history['val_acc'].append(v_acc)
            self.history['lr'].append(lr)

            is_best = v_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = v_acc
                self._save_checkpoint(epoch, v_acc)
                self._log_confusion_matrix(v_preds, v_labels, epoch,
                                           tag='Confusion Matrix/best')

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(v_loss)
                else:
                    self.scheduler.step()

            print(f"Epoch {epoch+1}/{self.epochs}  "
                  f"Loss {t_loss:.4f}/{v_loss:.4f}  "
                  f"Acc {t_acc:.1f}%/{v_acc:.1f}%"
                  + (f"  *best*" if is_best else ""))

        with open(self.history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        self.writer.close()
        print(f"\nTraining complete. Best val acc: {self.best_val_acc:.2f}%")
        print(f"Model saved to {self.save_path}")
        print(f"TensorBoard logs saved to {self.log_dir}")
        return self.history
