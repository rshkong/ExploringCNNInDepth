import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils import seed_worker

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _build_transforms(data_cfg, train=True):
    size = data_cfg['image_size']
    aug = data_cfg.get('augmentation', {}) if train else {}

    t = []
    if train and aug.get('random_resized_crop'):
        t.append(transforms.RandomResizedCrop(size, scale=(0.8, 1.0)))
    elif train:
        t.append(transforms.Resize((size, size)))
    else:
        resize_size = data_cfg.get('resize_size', int(size * 1.15))
        t += [transforms.Resize(resize_size), transforms.CenterCrop(size)]

    if aug.get('random_horizontal_flip'):
        t.append(transforms.RandomHorizontalFlip())
    if aug.get('random_rotation'):
        t.append(transforms.RandomRotation(aug['random_rotation']))
    if aug.get('color_jitter'):
        cj = aug['color_jitter']
        t.append(transforms.ColorJitter(
            brightness=cj.get('brightness', 0),
            contrast=cj.get('contrast', 0),
            saturation=cj.get('saturation', 0),
            hue=cj.get('hue', 0),
        ))

    t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t)


def get_dataloaders(config):
    data_cfg = config['data']
    seed = config.get('seed', 42)
    bs = data_cfg['batch_size']
    nw = data_cfg.get('num_workers', 2)
    root = data_cfg.get('root', './data')

    train_tf = _build_transforms(data_cfg, train=True)
    val_tf = _build_transforms(data_cfg, train=False)

    ds_train = datasets.OxfordIIITPet(
        root=root, split='trainval', target_types='category',
        download=True, transform=train_tf,
    )
    ds_val = datasets.OxfordIIITPet(
        root=root, split='trainval', target_types='category',
        download=True, transform=val_tf,
    )

    total = len(ds_train)
    val_size = int(total * data_cfg.get('val_split', 0.2))
    split_gen = torch.Generator().manual_seed(seed)
    loader_gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(total, generator=split_gen).tolist()

    train_loader = DataLoader(
        Subset(ds_train, idx[val_size:]),
        batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True,
        worker_init_fn=seed_worker, generator=loader_gen,
    )
    val_loader = DataLoader(
        Subset(ds_val, idx[:val_size]),
        batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True,
        worker_init_fn=seed_worker,
    )

    class_names = ds_train.classes
    return train_loader, val_loader, len(class_names), class_names
