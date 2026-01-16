# QSLVAE

Quasi-Symplectic Langevin Variational Autoencoder implementation in PyTorch.

## Installation

```bash
pip install torch torchvision
```

## Usage

Train on CIFAR-10:
```bash
python train.py --caption CIFAR10
```

Train on MNIST:
```bash
python train.py --caption MNIST --epochs 100
```

Train on SVHN:
```bash
python train.py --caption SVHN
```

## Key Parameters

- `--caption`: Dataset (CIFAR10, MNIST, SVHN)
- `--z_dim`: Latent dimension (default: 1024)
- `--K`: Number of flow steps (default: 5)
- `--epochs`: Training epochs (default: 100)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 2e-4)

See `params.py` for all available parameters.
# LangevinVAE
