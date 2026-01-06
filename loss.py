import torch
import torch.nn.functional as F

def get_default_weights():
    return {
        "zero_set_sdf": 10000.0,
        "zero_set_grad": 10.0,
        "volume_sdf": 0.0,
        "eikonal": 1.0,
        "predicted_grad": 1.0,
        "maximality": 100.0,
        "inscription": 500.0,
        "orthogonality": 0.03,
        "surface_reg": 1.0,
        "curvature": 1.0,
        
    }

def compute_losses(model, data, t, weights, device):
    """
    Compute all losses for Deep Medial Fields training
    
    Args:
        model: ShapeModel instance
        data: tuple of (zero_set_x, zero_set_grad_gt, volume_x, volume_sdf_gt)
        t: normalized training progress [0, 1]
        weights: dictionary of loss weights
        device: torch device
    
    Returns:
        total_loss: scalar tensor
        loss_dict: dictionary of individual losses
    """
    zero_set_x, zero_set_grad_gt, volume_x, volume_sdf_gt = data
    
    # Move data to device
    zero_set_x = zero_set_x.to(device)
    zero_set_grad_gt = zero_set_grad_gt.to(device) if zero_set_grad_gt is not None else None
    volume_x = volume_x.to(device)
    volume_sdf_gt = volume_sdf_gt.to(device) if volume_sdf_gt is not None else None
    
    total_loss = torch.tensor(0.0, device=device)
    loss_dict = {}
    
    # Zero set losses (surface points)
    zero_set_sdf, zero_set_agrad, _, _ = model.with_sdf_grad(zero_set_x)
    
    if weights["zero_set_sdf"] > 0:
        zero_set_sdf_loss = torch.mean(zero_set_sdf**2)
        loss_dict["Zero Set SDF"] = zero_set_sdf_loss
        total_loss += weights["zero_set_sdf"] * zero_set_sdf_loss
    
    if weights["zero_set_grad"] > 0 and zero_set_grad_gt is not None:
        zero_set_grad_loss = torch.mean((zero_set_agrad - zero_set_grad_gt)**2)
        loss_dict["Zero Set Gradient"] = zero_set_grad_loss
        total_loss += weights["zero_set_grad"] * zero_set_grad_loss
    
    # Volume losses
    sdf, agrad, pgrad, mf, mf_grad = model.with_mf_grad(volume_x)
    
    # Compute gradient norms
    agrad_norm = torch.norm(agrad, dim=-1, keepdim=True)
    pgrad_norm = torch.norm(pgrad, dim=-1, keepdim=True)
    
    # Compute medial axis projections
    c_dir = torch.sign(sdf) * agrad / (agrad_norm + 1e-8)
    c = (torch.maximum(mf, torch.abs(sdf)) - torch.abs(sdf)) * c_dir + volume_x
    c_sdf, _, _, _ = model.with_sdf_grad(c)
    
    if weights["volume_sdf"] > 0 and volume_sdf_gt is not None:
        volume_sdf_loss = torch.mean((sdf - volume_sdf_gt)**2)
        loss_dict["Volume SDF"] = volume_sdf_loss
        total_loss += weights["volume_sdf"] * volume_sdf_loss
    
    if weights["eikonal"] > 0:
        eikonal_loss = torch.mean((agrad_norm - 1.0)**2) + torch.mean((pgrad_norm - 1.0)**2)
        loss_dict["Eikonal"] = eikonal_loss
        total_loss += weights["eikonal"] * eikonal_loss
    
    if weights["predicted_grad"] > 0:
        predicted_grad_loss = torch.mean((agrad - pgrad)**2)
        loss_dict["Gradient Prediction"] = predicted_grad_loss
        total_loss += weights["predicted_grad"] * predicted_grad_loss
    
    if weights["surface_reg"] > 0:
        surface_reg_loss = torch.mean(torch.exp(-100.0 * torch.abs(sdf)))
        loss_dict["Surface Regularizer"] = surface_reg_loss
        total_loss += weights["surface_reg"] * surface_reg_loss
    
    # Curvature loss (for subset of points to save memory)
    if weights["curvature"] > 0:
        curv_x = volume_x[:2048]
        curv_grad = agrad[:2048]
        
        def compute_curvature_at_t(t_val):
            curv_points = curv_x + curv_grad * t_val
            _, curv_grad_out, _, _ = model.with_sdf_grad(curv_points)
            return curv_grad_out.sum(dim=0)
        
        # Compute curvature using finite differences
        eps = 1e-6
        curv_grad_plus = compute_curvature_at_t(eps)
        curv_grad_minus = compute_curvature_at_t(-eps)
        curvature = (curv_grad_plus - curv_grad_minus) / (2 * eps)
        
        curvature_loss = torch.mean(torch.sum(torch.abs(curvature), dim=0))
        loss_dict["Curvature"] = curvature_loss
        
        # Schedule curvature loss
        sched = torch.pow(torch.tensor(10.0, device=device), -(1.0 + 4.0 * t))
        total_loss += weights["curvature"] * sched * curvature_loss
    
    # Medial field losses
    if weights["maximality"] > 0:
        maximality_loss = torch.mean(F.relu(torch.abs(sdf) - mf)**2)
        loss_dict["Maximality"] = maximality_loss
        total_loss += weights["maximality"] * maximality_loss
    
    if weights["inscription"] > 0:
        inscription_loss = torch.mean((torch.abs(c_sdf) - mf)**2)
        loss_dict["Inscription"] = inscription_loss
        total_loss += weights["inscription"] * inscription_loss
    
    if weights["orthogonality"] > 0:
        orthogonality_loss = torch.mean(torch.sum(mf_grad * agrad, dim=-1)**2)
        loss_dict["Orthogonality"] = orthogonality_loss
        total_loss += weights["orthogonality"] * orthogonality_loss

    
    loss_dict["Total"] = total_loss
    return total_loss, loss_dict
