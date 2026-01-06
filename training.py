import torch
import os
from tqdm import trange
from loss import compute_losses

def save_checkpoint(checkpoint_path, model, optimizer, step, keep_checkpoints):
    """Save model checkpoint"""
    os.makedirs(checkpoint_path, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': step
    }
    
    # Save latest checkpoint
    latest_path = os.path.join(checkpoint_path, "latest.pth")
    torch.save(checkpoint, latest_path)
    
    # Save numbered checkpoint
    step_path = os.path.join(checkpoint_path, f"checkpoint_{step}.pth")
    torch.save(checkpoint, step_path)
    
    # Clean up old checkpoints if needed
    if keep_checkpoints > 0:
        checkpoint_files = []
        for f in os.listdir(checkpoint_path):
            if f.startswith("checkpoint_") and f.endswith(".pth"):
                step_num = int(f.split("_")[1].split(".")[0])
                checkpoint_files.append((step_num, f))
        
        checkpoint_files.sort(reverse=True)
        if len(checkpoint_files) > keep_checkpoints:
            for _, old_file in checkpoint_files[keep_checkpoints:]:
                old_path = os.path.join(checkpoint_path, old_file)
                if os.path.exists(old_path):
                    os.remove(old_path)

def train(model, optimizer, dataset, args, summary_fn, checkpoint_path, start_step=0):
    """Main training loop"""
    device = next(model.parameters()).device
    model.train()
    
    loss_values = []
    
    progress_bar = trange(start_step, args.total_iterations, desc="Training")
    
    for step in progress_bar:
        # Normalize training progress
        t = step / args.total_iterations
        
        # Sample batch
        data = dataset.sample_batch()
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Compute losses
        total_loss, loss_dict = compute_losses(model, data, t, args.weights, device)
        
        # Backward pass
        total_loss.backward()
        optimizer.step()
        
        # Store loss values
        loss_values.append({k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()})
        
        # Update progress bar
        progress_bar.set_postfix({"Loss": total_loss.item()})
        
        # Summary logging
        if (step - start_step) != 0 and step % args.summary_period == 0:
            summary_fn(model, step, loss_values)
            loss_values.clear()
        
        # Save checkpoint
        if (step - start_step) != 0 and step % args.checkpoint_period == 0:
            save_checkpoint(checkpoint_path, model, optimizer, step, args.keep_checkpoints)
    
    # Final checkpoint
    save_checkpoint(checkpoint_path, model, optimizer, args.total_iterations, args.keep_checkpoints)
    print("Training completed!")