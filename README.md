# Oxford-IIIT Pet Classification

PyTorch coursework code for Oxford-IIIT Pet image classification. The project trains:

- a custom CNN from scratch;
- a ResNet18 transfer-learning model;
- an improved custom CNN experiment with stronger augmentation, weight decay, and LR scheduling.
- a PyramidNet model adapted to 224x224 Oxford-IIIT Pet inputs and 37 classes.

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --config configs/custom_cnn.yaml
python train.py --config configs/custom_cnn_improved.yaml
python train.py --config configs/resnet18_transfer.yaml
python train.py --config configs/pyramidnet.yaml
```

The dataset is downloaded automatically to `data/`. Best checkpoints and config snapshots are saved to `checkpoints/`.

## Evaluate

```bash
python evaluate.py --config configs/custom_cnn.yaml
python evaluate.py --config configs/custom_cnn_improved.yaml
python evaluate.py --config configs/resnet18_transfer.yaml
python evaluate.py --config configs/pyramidnet.yaml
```

Evaluation writes confusion matrices, classification reports, and training curves to `results/`.

## TensorBoard

```bash
tensorboard --logdir runs
```

Each experiment logs loss, accuracy, learning rate, model summary, config, parameter counts, validation confusion matrices, and evaluation figures.

## Reproducibility

Each YAML config defines `seed` and `deterministic`. The code seeds Python, NumPy, PyTorch, CUDA, dataset splitting, and DataLoader workers. Checkpoints also store the model state, config, class names, history, and optimizer/scheduler state.
