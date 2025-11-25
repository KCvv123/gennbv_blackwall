import torch

def depth_to_pointcloud(depth_images, intrinsics, camera_poses, device="cuda:0"):
    """
    Convert depth images to 3D point clouds in world frame.
    
    Args:
        depth_images: (N, H, W) tensor of depth values
        intrinsics: (N, 3, 3) tensor of camera intrinsic matrices
        camera_poses: (N, 4, 4) tensor of camera-to-world transformation matrices
        device: torch device
        
    Returns:
        points_world: (N, H*W, 3) tensor of 3D points in world frame
    """
    N, H, W = depth_images.shape
    
    # Create meshgrid of pixel coordinates
    # u: x-coordinate (column index), v: y-coordinate (row index)
    u = torch.arange(W, device=device).float()
    v = torch.arange(H, device=device).float()
    u, v = torch.meshgrid(u, v, indexing='xy')  # (H, W)
    
    # Flatten pixel coordinates
    u = u.reshape(-1)  # (H*W)
    v = v.reshape(-1)  # (H*W)
    
    # Expand for batch size
    u = u.expand(N, -1)  # (N, H*W)
    v = v.expand(N, -1)  # (N, H*W)
    
    # Flatten depth images
    z = depth_images.reshape(N, -1)  # (N, H*W)
    
    # Extract intrinsics
    fx = intrinsics[:, 0, 0].unsqueeze(1)  # (N, 1)
    fy = intrinsics[:, 1, 1].unsqueeze(1)  # (N, 1)
    cx = intrinsics[:, 0, 2].unsqueeze(1)  # (N, 1)
    cy = intrinsics[:, 1, 2].unsqueeze(1)  # (N, 1)
    
    # Backproject to camera frame
    # x = (u - cx) * z / fx
    # y = (v - cy) * z / fy
    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    z_cam = z
    
    # Stack to create points in camera frame: (N, H*W, 3)
    # Note: Isaac Sim camera frame convention might differ. 
    # Usually -z is forward in OpenGL, +z in ROS/OpenCV?
    # Isaac Lab CameraCfg defaults to "ros" convention usually if specified, or USD default (-z forward).
    # Let's assume standard pinhole model where z is forward for now.
    points_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)
    
    # Transform to world frame
    # points_world = R * points_cam + t
    # Or using 4x4 matrix multiplication
    
    # Homogeneous coordinates: (N, H*W, 4)
    ones = torch.ones((N, H*W, 1), device=device)
    points_cam_hom = torch.cat([points_cam, ones], dim=-1)
    
    # Apply camera pose
    # camera_poses is (N, 4, 4) mapping camera to world
    # We need to transpose points for matmul: (N, 4, 4) @ (N, 4, H*W) -> (N, 4, H*W)
    # Or (N, H*W, 4) @ (N, 4, 4)^T
    
    points_world_hom = torch.bmm(points_cam_hom, camera_poses.transpose(1, 2))
    
    points_world = points_world_hom[..., :3]
    
    return points_world
