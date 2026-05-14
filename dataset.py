import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils import seed_worker

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _as_tuple(value):
    return tuple(value) if isinstance(value, list) else value


def _train_resize_crop(data_cfg, aug):
    size = data_cfg['image_size']
    transforms_list = []
    train_resize = data_cfg.get('train_resize')

    if train_resize:
        transforms_list.append(transforms.Resize(_as_tuple(train_resize)))

    crop_cfg = aug.get('random_resized_crop')
    if crop_cfg:
        transforms_list.append(transforms.RandomResizedCrop(
            size,
            scale=tuple(crop_cfg.get('scale', (0.8, 1.0))),
            ratio=tuple(crop_cfg.get('ratio', (0.75, 1.3333333333333333))),
        ))
    elif train_resize:
        transforms_list.append(transforms.CenterCrop(size))
    else:
        transforms_list.append(transforms.Resize((size, size)))

    return transforms_list


def _val_resize_crop(data_cfg):
    size = data_cfg['image_size']
    val_resize = data_cfg['val_resize']
    return [transforms.Resize(_as_tuple(val_resize)), transforms.CenterCrop(size)]


def _augmentation_transforms(aug):
    transforms_list = []

    if aug.get('random_horizontal_flip'):
        transforms_list.append(transforms.RandomHorizontalFlip())
    if aug.get('random_rotation'):
        transforms_list.append(transforms.RandomRotation(aug['random_rotation']))
    if aug.get('color_jitter'):
        cj = aug['color_jitter']
        transforms_list.append(transforms.ColorJitter(
            brightness=cj.get('brightness', 0),
            contrast=cj.get('contrast', 0),
            saturation=cj.get('saturation', 0),
            hue=cj.get('hue', 0),
        ))
    if aug.get('random_affine'):
        affine = aug['random_affine']
        transforms_list.append(transforms.RandomAffine(
            degrees=affine.get('degrees', 0),
            translate=tuple(affine['translate']) if affine.get('translate') else None,
            scale=tuple(affine['scale']) if affine.get('scale') else None,
            shear=affine.get('shear'),
        ))

    return transforms_list


def _build_transforms(data_cfg, train=True):
    aug = data_cfg.get('augmentation', {}) if train else {}

    transform_list = _train_resize_crop(data_cfg, aug) if train else _val_resize_crop(data_cfg)
    transform_list += _augmentation_transforms(aug)
    transform_list += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(transform_list)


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


def get_eval_loader(config, split='val'):
    if split not in {'val', 'test'}:
        raise ValueError(f"split must be 'val' or 'test', got {split}")

    data_cfg = config['data']
    seed = config.get('seed', 42)
    bs = data_cfg['batch_size']
    nw = data_cfg.get('num_workers', 2)
    root = data_cfg.get('root', './data')
    eval_tf = _build_transforms(data_cfg, train=False)

    if split == 'test':
        dataset = datasets.OxfordIIITPet(
            root=root, split='test', target_types='category',
            download=True, transform=eval_tf,
        )
    else:
        ds_val = datasets.OxfordIIITPet(
            root=root, split='trainval', target_types='category',
            download=True, transform=eval_tf,
        )
        total = len(ds_val)
        val_size = int(total * data_cfg.get('val_split', 0.2))
        split_gen = torch.Generator().manual_seed(seed)
        idx = torch.randperm(total, generator=split_gen).tolist()
        dataset = Subset(ds_val, idx[:val_size])

    loader = DataLoader(
        dataset,
        batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True,
        worker_init_fn=seed_worker,
    )
    class_names = dataset.dataset.classes if isinstance(dataset, Subset) else dataset.classes
    return loader, len(class_names), class_names
