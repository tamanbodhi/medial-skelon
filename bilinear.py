import torch
import torch.nn.functional as F

def sample_bilinear(images, uv, clamp=False):
    """
    Bilinear sampling from images using UV coordinates
    
    Args:
        images: N x H x W x C tensor
        uv: N x S x 2 tensor with coordinates in [0, 1]
        clamp: bool, whether to clamp coordinates
    
    Returns:
        N x S x C tensor of sampled values
    """
    device = images.device
    
    if clamp:
        uv = torch.clamp(uv, 0.0, 0.999999)
    
    # Get image dimensions
    N, H, W, C = images.shape
    _, S, _ = uv.shape
    
    # Convert UV coordinates to pixel coordinates
    image_dims = torch.tensor([H, W], device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    im_uv = uv * (image_dims - 1)
    
    # Get corner coordinates
    min_corner = torch.floor(im_uv)
    max_corner = min_corner + 1
    
    corners = torch.stack([
        min_corner, 
        max_corner,
        torch.stack([min_corner[..., 0], max_corner[..., 1]], dim=-1),
        torch.stack([max_corner[..., 0], min_corner[..., 1]], dim=-1)
    ], dim=-2)  # N x S x 4 x 2
    
    # Check if corners are inside image bounds
    inside = torch.logical_and(corners >= 0, corners < image_dims.unsqueeze(-2))
    inside = torch.logical_and(inside[..., 0:1], inside[..., 1:2])  # N x S x 4 x 1
    
    # Clamp corner indices
    corner_inds = torch.where(inside.expand(-1, -1, -1, 2), corners, torch.zeros_like(corners))
    corner_inds = corner_inds.long()
    
    # Create batch indices
    batch_inds = torch.arange(N, device=device).reshape(-1, 1, 1).expand(-1, S, 4)
    
    # Sample from corners
    corner_samples = images[batch_inds, corner_inds[..., 0], corner_inds[..., 1]]  # N x S x 4 x C
    corner_samples = torch.where(inside.expand(-1, -1, -1, C), corner_samples, torch.zeros_like(corner_samples))
    
    # Calculate interpolation weights
    rel_uv = im_uv.unsqueeze(-2) - corners  # N x S x 4 x 2
    mix = 1.0 - torch.abs(rel_uv)  # N x S x 4 x 2
    
    # Apply bilinear interpolation
    mixed = corner_samples * mix[..., 0:1] * mix[..., 1:2]  # N x S x 4 x C
    val = mixed.sum(dim=-2)  # N x S x C
    
    return val
