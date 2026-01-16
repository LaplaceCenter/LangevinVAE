import os
import time
import math
import torch
import torch.optim as optim
import csv

from params import build_args
from data import build_dataloaders
from model_qslvae import QSLVAE


def train_one_epoch(model, loader, optimizer, device, log_interval=100):
    model.train()
    running_elbo = 0.0
    for i, (x, _) in enumerate(loader):
        x = x.to(device)
        optimizer.zero_grad()
        loss = -model.elbo(x)
        loss.backward()
        optimizer.step()
        running_elbo += -loss.item()
        if (i + 1) % log_interval == 0:
            with torch.enable_grad():
                nll = model.nll(x, n_is=4).item()
            dims = x.size(1) * x.size(2) * x.size(3)
            bpd = nll / (dims * math.log(2.0))
            print(f'[{i+1}/{len(loader)}] ELBO: {running_elbo / (i+1):.4f} | NLL: {nll:.4f} | bpd: {bpd:.4f}')
    return running_elbo / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_elbo = 0.0
    total_nll = 0.0
    total_bpd = 0.0
    with torch.enable_grad():
        for x, _ in loader:
            x = x.to(device)
            total_elbo += model.elbo(x).item()
            nll_val = model.nll(x, n_is=8).item()
            total_nll += nll_val
            dims = x.size(1) * x.size(2) * x.size(3)
            total_bpd += nll_val / (dims * math.log(2.0))
    denom = max(1, len(loader))
    return total_elbo / denom, total_nll / denom, total_bpd / denom


def main():
    parser = build_args()
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, val_loader, test_loader = build_dataloaders(args)

    model = QSLVAE(
        z_dim=args.z_dim,
        K=args.K,
        temp_method=args.temp_method,
        vary_eps=args.vary_eps,
        max_lf=args.max_lf,
        init_lf=args.init_lf,
        init_alpha=args.init_alpha,
        init_T_0=args.init_T_0,
        nu=args.nu,
        num_mixtures=args.num_mixtures,
    ).to(device)

    optimizer = optim.Adamax(model.parameters(), lr=args.lr, eps=args.adamax_eps)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    csv_filename = os.path.join(args.checkpoint_dir, f'training_log_{args.caption}.csv')
    csv_headers = ['epoch', 'train_elbo', 'val_elbo', 'test_elbo', 'val_nll', 'test_nll', 'val_bpd', 'test_bpd', 'epoch_time']
    
    with open(csv_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(csv_headers)
    
    best_val_elbo = -1e9
    es_epochs = 0

    print(f'Starting training for {args.epochs} epochs...')
    print(f'Dataset: {args.caption}')
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_elbo = train_one_epoch(model, train_loader, optimizer, device, args.print_interval)
        val_elbo, val_nll, val_bpd = evaluate(model, val_loader, device)
        test_elbo, test_nll, test_bpd = evaluate(model, test_loader, device)
        epoch_time = time.time() - t0
        
        print(f'Epoch {epoch}/{args.epochs} ({epoch_time:.2f}s) | Train ELBO: {train_elbo:.4f} | Val ELBO: {val_elbo:.4f} | Val NLL: {val_nll:.4f} | Val bpd: {val_bpd:.4f}')
        print(f'  Test ELBO: {test_elbo:.4f} | Test NLL: {test_nll:.4f} | Test bpd: {test_bpd:.4f}')

        with open(csv_filename, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                epoch, train_elbo, val_elbo, test_elbo, 
                val_nll, test_nll, val_bpd, test_bpd, epoch_time
            ])

        if val_elbo > best_val_elbo:
            best_val_elbo = val_elbo
            es_epochs = 0
            checkpoint_path = os.path.join(args.checkpoint_dir, f'best_qslvae_{args.caption}.pt')
            torch.save(model.state_dict(), checkpoint_path)
            print(f'  Saved best model (val ELBO: {val_elbo:.4f})')
        else:
            es_epochs += 1
            if args.early_stopping_epochs > 0 and es_epochs >= args.early_stopping_epochs:
                print(f'Early stopping at epoch {epoch}')
                break

    print(f'\nTraining completed.')
    print(f'Best validation ELBO: {best_val_elbo:.4f}')
    print(f'Training log saved to: {csv_filename}')


if __name__ == '__main__':
    main()
