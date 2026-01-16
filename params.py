import argparse


def build_args():
    parser = argparse.ArgumentParser(description='Train QSLVAE model')
    
    parser.add_argument('--z_dim', type=int, default=1024, help='Latent dimension')
    parser.add_argument('--K', type=int, default=5, help='Number of flow steps')
    parser.add_argument('--nu', type=float, default=0.02, help='Damping factor')
    parser.add_argument('--temp_method', type=str, default='free', 
                       choices=['free', 'fixed', 'none'], 
                       help='Temperature scheduling method')
    parser.add_argument('--vary_eps', type=str, default='true', 
                       help='Whether to vary step size per flow step')
    parser.add_argument('--max_lf', type=float, default=0.5, 
                       help='Maximum step size')
    parser.add_argument('--init_lf', type=float, default=0.001, 
                       help='Initial step size')
    parser.add_argument('--init_alpha', type=float, default=0.9, 
                       help='Initial temperature parameter (for free method)')
    parser.add_argument('--init_T_0', type=float, default=1.5, 
                       help='Initial temperature (for fixed method)')
    parser.add_argument('--num_mixtures', type=int, default=5, 
                       help='Number of mixture components (unused in current implementation)')
    
    parser.add_argument('--caption', type=str, default='CIFAR10', 
                       choices=['CIFAR10', 'SVHN', 'MNIST'],
                       help='Dataset name')
    parser.add_argument('--epochs', type=int, default=100, 
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, 
                       help='Training batch size')
    parser.add_argument('--batch_size_val', type=int, default=64, 
                       help='Validation batch size')
    parser.add_argument('--batch_size_test', type=int, default=64, 
                       help='Test batch size')
    parser.add_argument('--lr', type=float, default=2e-4, 
                       help='Learning rate')
    parser.add_argument('--adamax_eps', type=float, default=1e-7, 
                       help='Adamax epsilon parameter')
    parser.add_argument('--early_stopping_epochs', type=int, default=20, 
                       help='Early stopping patience (0 to disable)')
    
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', 
                       help='Directory for saving checkpoints and logs')
    parser.add_argument('--print_interval', type=int, default=100, 
                       help='Print training progress every N batches')
    parser.add_argument('--num_workers', type=int, default=4, 
                       help='Number of data loading workers')
    
    parser.add_argument('--seed', type=int, default=92948, 
                       help='Random seed')
    
    return parser
