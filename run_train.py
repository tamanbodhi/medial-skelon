import os
import torch
from config import get_args
from data import get_dataset
from model import build_and_restore_model
from summary_complete import get_summary_fn
from training import train

def main():
    args = get_args()
    
    # Set device
    device = torch.device(args.device if hasattr(args, 'device') else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set up paths
    experiment_path = os.path.join(args.experiments_dir, args.experiment_name)
    checkpoint_path = os.path.join(experiment_path, "checkpoint/lamp2")
    summary_path = os.path.join(experiment_path, "summary")
    
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(summary_path, exist_ok=True)
    
    # Load dataset
    dataset, dimensions = get_dataset(args.dataset, args.datasets_dir, args.batch_size, device)
    print(f"Loaded {dimensions}D dataset: {args.dataset}")
    
    # Build and restore model
    model, optimizer, start_step = build_and_restore_model(
        dimensions, args, checkpoint_path, args.model_seed, device
    )
    
    print(f"Model initialized. Starting from step {start_step}")
    
    # Create summary function
    summary_fn = get_summary_fn(summary_path, dimensions)
    
    # Start training
    print("Beginning training...")
    train(model, optimizer, dataset, args, summary_fn, checkpoint_path, start_step)

if __name__ == "__main__":
    main()
