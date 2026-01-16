import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T


def build_dataloaders(args):
    transform = T.Compose([T.ToTensor()])
    
    if args.caption.upper() == 'MNIST':
        transform = T.Compose([T.Resize(32), T.ToTensor()])
        train_set = torchvision.datasets.MNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_set = torchvision.datasets.MNIST(
            root='./data', train=False, download=True, transform=transform
        )
    elif args.caption.upper() == 'CIFAR10':
        train_set = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform
        )
        test_set = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform
        )
    elif args.caption.upper() == 'SVHN':
        train_set = torchvision.datasets.SVHN(
            root='./data', split='train', download=True, transform=transform
        )
        test_set = torchvision.datasets.SVHN(
            root='./data', split='test', download=True, transform=transform
        )
    else:
        raise ValueError(f'Unknown dataset: {args.caption}')

    train_loader = DataLoader(
        train_set, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        test_set, 
        batch_size=args.batch_size_val, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_set, 
        batch_size=args.batch_size_test, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
