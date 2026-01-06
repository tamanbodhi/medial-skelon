import os
import torch
import numpy as np
import skimage.io
import skimage.morphology
import skimage.filters
import scipy.ndimage.morphology as morph
import trimesh
from bilinear import sample_bilinear

scenes_2d = {"octopus", "koch", "giraffe", "m", "maple", "statue","hor","tagila","device106","lamp1"}

scenes_3d = {"mecha", "armadillo", "bunny", "horse", "lucy", "rocker-arm"}

class Scene2DDataset:
    def __init__(self, name, data_directory, batch_size, device):
        self.batch_size = batch_size
        self.device = device
        
        # Load and process image
        image_path = os.path.join(data_directory, name + ".png")
        im = skimage.io.imread(image_path)[:, :, 0]
        
        # Resize to high resolution
        from skimage.transform import resize
        im = resize(im, (4096, 4096), anti_aliasing=True, preserve_range=True)
        im = (im > 128).astype(np.uint8) * 255
        
        max_dim = max(im.shape[0], im.shape[1])
        
        # Compute signed distance field
        dt_out = morph.distance_transform_edt(im > 128)
        dt_in = morph.distance_transform_edt(im <= 128)
        self.sdf_gt = (dt_out - dt_in) / max_dim
        
        # Compute edge gradients
        edge_grad_x, edge_grad_y = np.gradient(im.astype(np.float32))
        edge_grad_x = skimage.filters.gaussian(edge_grad_x, sigma=5.0)
        edge_grad_y = skimage.filters.gaussian(edge_grad_y, sigma=5.0)
        edge_grad_gt = np.stack([edge_grad_x, edge_grad_y], axis=-1)
        
        # Find edge pixels
        edges = np.logical_xor(skimage.morphology.dilation(im > 128), im > 128)
        edge_indices = np.stack(np.nonzero(edges), axis=-1).astype(np.float32)
        edge_xy = edge_indices / max_dim - 0.5
        
        # Get gradients at edge points
        edge_grad_vals = edge_grad_gt[edges]
        edge_grad_vals = edge_grad_vals / (np.linalg.norm(edge_grad_vals, axis=-1, keepdims=True) + 1e-8)
        
        # Get SDF values at edge points  
        edge_sdf_vals = self.sdf_gt[edges]
        
        # Project to surface
        edge_xy = edge_xy - edge_grad_vals * edge_sdf_vals[:, None]
        
        # Convert to tensors
        self.edge_xy = torch.tensor(edge_xy, dtype=torch.float32, device=device)
        self.edge_grad_gt = torch.tensor(edge_grad_vals, dtype=torch.float32, device=device)
        self.n_edges = self.edge_xy.shape[0]
        
        # Convert SDF to tensor
        self.sdf_gt_tensor = torch.tensor(self.sdf_gt, dtype=torch.float32, device=device)
    
    def sdf_oracle(self, p):
        """Sample SDF at arbitrary points using bilinear interpolation"""
        # Convert coordinates from [-0.5, 0.5] to [0, 1]
        uv = p + 0.5
        sdf_values = sample_bilinear(
            self.sdf_gt_tensor.unsqueeze(0).unsqueeze(-1),
            uv.unsqueeze(0), 
            clamp=True
        )
        return sdf_values.squeeze(0).squeeze(-1)
    
    def sample_batch(self):
        """Sample a batch of training data"""
        # Sample edge points
        edge_indices = torch.randint(0, self.n_edges, (self.batch_size,), device=self.device)
        zero_set_xy = self.edge_xy[edge_indices]
        zero_set_grad_gt = self.edge_grad_gt[edge_indices]
        
        # Sample volume points around surface
        offsets = 0.5 * torch.randn_like(zero_set_xy)
        area_xy = zero_set_xy + offsets
        area_sdf_gt = self.sdf_oracle(area_xy)
        
        return zero_set_xy, zero_set_grad_gt, area_xy, area_sdf_gt

class Scene3DDataset:
    def __init__(self, name, data_directory, batch_size, device, n_samples=2**23):
        self.batch_size = batch_size
        self.device = device
        
        # Load mesh
        mesh_path = os.path.join(data_directory, name + ".obj")
        mesh = trimesh.load_mesh(mesh_path)
        
        # Sample oriented points from surface
        points, face_indices = trimesh.sample.sample_surface(mesh, n_samples)
        
        # Get vertex indices for sampled faces
        vertex_indices = mesh.faces[face_indices]
        vertex_positions = mesh.vertices[vertex_indices]
        vertex_normals = mesh.vertex_normals[vertex_indices]
        
        # Compute barycentric coordinates and interpolate normals
        barycentric = trimesh.triangles.points_to_barycentric(vertex_positions, points)
        point_normals = np.sum(barycentric[..., None] * vertex_normals, axis=1)
        point_normals = point_normals / (np.linalg.norm(point_normals, axis=-1, keepdims=True) + 1e-8)
        
        # Normalize mesh to unit scale
        points = points - np.median(points, axis=0, keepdims=True)
        diag = np.max(points, axis=0, keepdims=True) - np.min(points, axis=0, keepdims=True)
        points = points / np.max(diag)
        
        # Convert to tensors
        self.points = torch.tensor(points, dtype=torch.float32, device=device)
        self.normals = torch.tensor(point_normals, dtype=torch.float32, device=device)
        self.n_samples = self.points.shape[0]
    
    def sample_batch(self):
        """Sample a batch of training data"""
        # Sample surface points
        surface_indices = torch.randint(0, self.n_samples, (self.batch_size,), device=self.device)
        zero_set_x = self.points[surface_indices]
        zero_set_grad_gt = self.normals[surface_indices]
        
        # Sample volume points around surface
        offsets = 0.5 * torch.randn_like(zero_set_x)
        area_x = zero_set_x + offsets
        area_sdf_gt = None  # Not available for 3D
        
        return zero_set_x, zero_set_grad_gt, area_x, area_sdf_gt

def get_dataset(name, data_directory, batch_size, device):
    """Create dataset for given scene"""
    if name in scenes_2d:
        dataset = Scene2DDataset(name, data_directory, batch_size, device)
        dimensions = 2
    elif name in scenes_3d:
        dataset = Scene3DDataset(name, data_directory, batch_size, device)
        dimensions = 3
    else:
        raise ValueError("Unknown Dataset '{}'".format(name))
    
    return dataset, dimensions
