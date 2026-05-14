# Oxford-IIIT Pet Classification

PyTorch coursework code for Oxford-IIIT Pet image classification. The project trains:

- a custom CNN from scratch;
- a ResNet18 transfer-learning model;
- a PyramidNet model adapted to 224x224 Oxford-IIIT Pet inputs and 37 classes.

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --config configs/custom_cnn_v3.yaml
python train.py --config configs/resnet18_transfer.yaml
python train.py --config configs/pyramidnet.yaml
```
### Available model config:
- `custom_cnn.yaml`: a vgg like cnn
- `custom_cnn_v2.yaml`: our proposed cnn with dynamic convolutional attention, but does not contain residual connections and contains only one convolutional attention block
- `custom_cnn_v3`: our main proposed cnn that equipped with multiple blocks and residual connections 
- `resnet18_xxx`:series of resnet18 loaded from torchvision module

The dataset is downloaded automatically to `data/`. Each training run gets its own id. Logs and checkpoints are saved to:

```text
runs/<experiment_name>/<run_id>/
checkpoints/<experiment_name>/<run_id>/
```

You can set the run id manually:

```bash
python train.py --config configs/custom_cnn_v3.yaml --run-id aug_01
```

## Evaluate

```bash
python evaluate.py --config configs/custom_cnn_v3.yaml --run-id 20260514-070753 --split test
python evaluate.py --config configs/resnet18_transfer.yaml --run-id 20260513-224808 --split test

```

By default, evaluation uses the latest run for that experiment. To evaluate a specific run:

```bash
python evaluate.py --config configs/custom_cnn.yaml --run-id aug_01
```

Evaluation writes confusion matrices, classification reports, and training curves to:

```text
results/<experiment_name>/<run_id>/
```

## TensorBoard

```bash
tensorboard --logdir runs
```

Each experiment logs loss, accuracy, learning rate, model summary, config, parameter counts, validation confusion matrices, and evaluation figures.

## Reproducibility

Each YAML config defines `seed`. The code seeds Python, NumPy, PyTorch, CUDA, dataset splitting, and DataLoader workers. Checkpoints also store the model state, config, class names, history, and optimizer/scheduler state.
