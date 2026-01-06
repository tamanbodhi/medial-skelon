import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os

class FourierEncoding(nn.Module):
    def __init__(self, dimensions, n_basis, freq_sigma):
        super().__init__()
        self.dimensions = dimensions
        self.n_basis = n_basis
        self.freq_sigma = freq_sigma
        
        # Initialize frequency weights
        weights = torch.randn(dimensions, n_basis) * freq_sigma * 2 * math.pi
        self.register_buffer('freq', weights)
        
        # Calculate magnitude for normalization
        magnitude = torch.norm(self.freq, dim=0, keepdim=True)
        self.register_buffer('magnitude', magnitude)
    
    def forward(self, position):
        # Project positions onto frequency basis
        projection = torch.matmul(position, self.freq)
        
        # Apply sine and cosine encoding with normalization
        sin_enc = torch.sin(projection) / (self.magnitude * 1000.0)
        cos_enc = torch.cos(projection) / (self.magnitude * 1000.0)
        
        return torch.cat([position, sin_enc, cos_enc], dim=-1)

class ShapeModel(nn.Module):
    def __init__(self, dimensions, n_common_layers, n_per_head_layers, 
                 common_layer_units, per_head_units, n_fourier_basis, fourier_freq_sigma):
        super().__init__()
        self.dimensions = dimensions
        
        # Position encoding
        self.position_encoding = FourierEncoding(dimensions, n_fourier_basis, fourier_freq_sigma)
        
        # Calculate input size after Fourier encoding
        fourier_dim = dimensions + 2 * n_fourier_basis
        
        # Common backbone layers
        common_layers = []
        input_dim = fourier_dim
        
        for i in range(n_common_layers):
            layer = nn.Linear(input_dim, common_layer_units)
            # Spherical initialization
            nn.init.normal_(layer.weight, 0, math.sqrt(2.0 / input_dim))
            nn.init.zeros_(layer.bias)
            common_layers.append(layer)
            input_dim = common_layer_units
        
        self.common_layers = nn.ModuleList(common_layers)
        
        # Activation function
        self.activation = lambda x: F.softplus(100 * x) / 100
        
        # SDF head
        sdf_head = []
        input_dim = common_layer_units
        for i in range(n_per_head_layers):
            layer = nn.Linear(input_dim, per_head_units)
            nn.init.normal_(layer.weight, 0, math.sqrt(2.0 / input_dim))
            nn.init.zeros_(layer.bias)
            sdf_head.append(layer)
            input_dim = per_head_units
        
        # Final SDF layer
        final_sdf = nn.Linear(input_dim, 1)
        nn.init.normal_(final_sdf.weight, 0, math.sqrt(2.0 / input_dim))
        nn.init.zeros_(final_sdf.bias)
        sdf_head.append(final_sdf)
        self.sdf_head = nn.ModuleList(sdf_head)
        
        # Gradient head
        grad_head = []
        input_dim = common_layer_units
        for i in range(n_per_head_layers):
            layer = nn.Linear(input_dim, per_head_units)
            grad_head.append(layer)
            input_dim = per_head_units
        
        final_grad = nn.Linear(input_dim, dimensions)
        grad_head.append(final_grad)
        self.grad_head = nn.ModuleList(grad_head)
        
        # Inner medial field head
        inner_mf_head = []
        input_dim = common_layer_units
        for i in range(n_per_head_layers):
            layer = nn.Linear(input_dim, per_head_units)
            inner_mf_head.append(layer)
            input_dim = per_head_units
        
        final_inner_mf = nn.Linear(input_dim, 1)
        inner_mf_head.append(final_inner_mf)
        self.inner_mf_head = nn.ModuleList(inner_mf_head)
        
        # Outer medial field head
        outer_mf_head = []
        input_dim = common_layer_units
        for i in range(n_per_head_layers):
            layer = nn.Linear(input_dim, per_head_units)
            outer_mf_head.append(layer)
            input_dim = per_head_units
        
        final_outer_mf = nn.Linear(input_dim, 1)
        outer_mf_head.append(final_outer_mf)
        self.outer_mf_head = nn.ModuleList(outer_mf_head)
    
    def forward(self, position):
        # Apply Fourier encoding
        net = self.position_encoding(position)
        
        # Pass through common layers
        for layer in self.common_layers:
            net = self.activation(layer(net))
        
        common_feature = net
        
        # SDF branch
        sdf_net = common_feature
        for i, layer in enumerate(self.sdf_head):
            if i < len(self.sdf_head) - 1:
                sdf_net = self.activation(layer(sdf_net))
            else:
                sdf_net = layer(sdf_net)
        sdf = sdf_net
        
        # Gradient branch
        grad_net = common_feature
        for i, layer in enumerate(self.grad_head):
            if i < len(self.grad_head) - 1:
                grad_net = self.activation(layer(grad_net))
            else:
                grad_net = layer(grad_net)
        grad = grad_net
        
        # Inner medial field branch
        inner_mf_net = common_feature
        for i, layer in enumerate(self.inner_mf_head):
            if i < len(self.inner_mf_head) - 1:
                inner_mf_net = self.activation(layer(inner_mf_net))
            else:
                inner_mf_net = layer(inner_mf_net)
        inner_mf = inner_mf_net
        
        # Outer medial field branch
        outer_mf_net = common_feature
        for i, layer in enumerate(self.outer_mf_head):
            if i < len(self.outer_mf_head) - 1:
                outer_mf_net = self.activation(layer(outer_mf_net))
            else:
                outer_mf_net = layer(outer_mf_net)
        outer_mf = outer_mf_net
        
        # Select medial field based on SDF sign
        mf = torch.where(sdf < 0, inner_mf, outer_mf)
        
        return sdf, grad, mf
    
    def with_sdf_grad(self, position):
        """Compute SDF, analytic gradients, predicted gradients, and medial field"""
        position = position.requires_grad_(True)
        
        sdf, pgrad, mf = self.forward(position)
        
        # Compute analytic gradients
        sdf_sum = sdf.sum()
        agrad = torch.autograd.grad(sdf_sum, position, create_graph=True)[0]
        
        return sdf, agrad, pgrad, mf
    
    def with_mf_grad(self, position):
        """Compute all outputs including medial field gradients"""
        position = position.requires_grad_(True)
        
        sdf, agrad, pgrad, mf = self.with_sdf_grad(position)
        
        # Compute medial field gradients
        mf_sum = mf.sum()
        mf_grad = torch.autograd.grad(mf_sum, position, create_graph=True)[0]
        
        return sdf, agrad, pgrad, mf, mf_grad

def build_and_restore_model(dimensions, args, checkpoint_path, seed, device):
    """Build model and restore from checkpoint if available"""
    torch.manual_seed(seed)
    
    model = ShapeModel(
        dimensions=dimensions,
        n_common_layers=args.common_layers,
        n_per_head_layers=args.per_head_layers,
        common_layer_units=args.common_layer_units,
        per_head_units=args.per_head_units,
        n_fourier_basis=args.n_fourier_basis,
        fourier_freq_sigma=args.fourier_freq_sigma
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    step = 0
    
    # Try to restore from checkpoint
    checkpoint_file = os.path.join(checkpoint_path, "latest.pth")
    if os.path.exists(checkpoint_file):
        checkpoint = torch.load(checkpoint_file, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        step = checkpoint['step']
        print(f"Restored model from step {step}")
    
    return model, optimizer, step
