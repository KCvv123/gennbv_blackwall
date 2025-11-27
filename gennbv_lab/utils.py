import torch
import warp as wp
import numpy as np

# Try to import PyCUDA for original raycasting implementation
try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    from pycuda.compiler import SourceModule
    PYCUDA_AVAILABLE = True
except ImportError:
    PYCUDA_AVAILABLE = False
    print("[Warning] PyCUDA not available. Will use Warp for raycasting.")

# Initialize Warp
wp.init()

@wp.kernel
def bresenham3D_kernel(
    source_pts: wp.array(dtype=int, ndim=2),
    target_pts: wp.array(dtype=int, ndim=2),
    trajectory_pts: wp.array(dtype=int, ndim=3),
    trajectory_lengths: wp.array(dtype=int, ndim=1),
    map_size: int,
    max_pts_per_ray: int
):
    ray_idx = wp.tid()
    
    # Source point (same for all rays in this batch usually, or per ray?)
    # The original code had source_pts as [1, 3] or [N, 3]?
    # Original: pts_source (tensor), pts_target (tensor)
    # "source_pts = pts_source.int().contiguous()"
    # "target_pts = pts_target.int().contiguous()"
    # If source_pts has 1 row, we use it for all. If N, we use per ray.
    # Let's assume 1-to-1 or 1-to-Many. 
    # The original kernel used source_pts[0], source_pts[1], source_pts[2] -> implied single source.
    
    sx_start = source_pts[0, 0]
    sy_start = source_pts[0, 1]
    sz_start = source_pts[0, 2]
    
    tx = target_pts[ray_idx, 0]
    ty = target_pts[ray_idx, 1]
    tz = target_pts[ray_idx, 2]
    
    # Bresenham 3D
    x1, y1, z1 = sx_start, sy_start, sz_start
    x2, y2, z2 = tx, ty, tz
    
    dx = wp.abs(x2 - x1)
    dy = wp.abs(y2 - y1)
    dz = wp.abs(z2 - z1)
    
    xs = 1 if x2 > x1 else -1
    ys = 1 if y2 > y1 else -1
    zs = 1 if z2 > z1 else -1
    
    # Driving axis
    if dx >= dy and dx >= dz:
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while x1 != x2:
            if trajectory_lengths[ray_idx] >= max_pts_per_ray:
                break
            
            # Add point
            idx = trajectory_lengths[ray_idx]
            trajectory_pts[ray_idx, idx, 0] = x1
            trajectory_pts[ray_idx, idx, 1] = y1
            trajectory_pts[ray_idx, idx, 2] = z1
            trajectory_lengths[ray_idx] = idx + 1
            
            x1 += xs
            if p1 >= 0:
                y1 += ys
                p1 -= 2 * dx
            if p2 >= 0:
                z1 += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
            
    elif dy >= dx and dy >= dz:
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while y1 != y2:
            if trajectory_lengths[ray_idx] >= max_pts_per_ray:
                break
                
            idx = trajectory_lengths[ray_idx]
            trajectory_pts[ray_idx, idx, 0] = x1
            trajectory_pts[ray_idx, idx, 1] = y1
            trajectory_pts[ray_idx, idx, 2] = z1
            trajectory_lengths[ray_idx] = idx + 1
            
            y1 += ys
            if p1 >= 0:
                x1 += xs
                p1 -= 2 * dy
            if p2 >= 0:
                z1 += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
            
    else:
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while z1 != z2:
            if trajectory_lengths[ray_idx] >= max_pts_per_ray:
                break
                
            idx = trajectory_lengths[ray_idx]
            trajectory_pts[ray_idx, idx, 0] = x1
            trajectory_pts[ray_idx, idx, 1] = y1
            trajectory_pts[ray_idx, idx, 2] = z1
            trajectory_lengths[ray_idx] = idx + 1
            
            z1 += zs
            if p1 >= 0:
                y1 += ys
                p1 -= 2 * dz
            if p2 >= 0:
                x1 += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx

    # Add the last point if space permits
    if trajectory_lengths[ray_idx] < max_pts_per_ray:
        idx = trajectory_lengths[ray_idx]
        trajectory_pts[ray_idx, idx, 0] = x2
        trajectory_pts[ray_idx, idx, 1] = y2
        trajectory_pts[ray_idx, idx, 2] = z2
        trajectory_lengths[ray_idx] = idx + 1


def bresenham3D_pycuda(pts_source, pts_target, map_size):
    """
    PyCUDA implementation of Bresenham 3D raycasting.
    Ported from original GenNBV.
    """
    if not PYCUDA_AVAILABLE:
        print("[Warning] PyCUDA not available. Falling back to Warp.")
        return bresenham3D_warp(pts_source, pts_target, map_size)

    if isinstance(map_size, list):
        assert len(map_size) == 3 and map_size[0] == map_size[1] == map_size[2], "map_size must be cubic"
        map_size = map_size[0]

    # Keep data on GPU if already there
    device = pts_source.device
    source_pts = pts_source.int().contiguous()
    target_pts = pts_target.int().contiguous()
    num_rays = target_pts.shape[0]
    
    # Optimize max_pts_per_ray calculation based on manhattan distance
    # max_pts_per_ray = min(map_size * 3, int(1.2 * torch.max(torch.abs(target_pts - source_pts.expand_as(target_pts)).sum(dim=1))))
    max_pts_per_ray = map_size * 3
    
    # Allocate output memory directly on GPU
    trajectory_pts = torch.zeros((num_rays, max_pts_per_ray, 3), dtype=torch.int32, device=device)
    trajectory_lengths = torch.zeros(num_rays, dtype=torch.int32, device=device)

    kernel_code = """
    __device__ __forceinline__ int max3(int a, int b, int c) {
        return max(max(a, b), c);
    }

    __device__ void bresenham_line_3d(
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        int *__restrict__ trajectory,
        int *__restrict__ length,
        const int map_size,
        const int max_pts_per_ray) {
        
        const int dx = abs(x1 - x0);
        const int dy = abs(y1 - y0);
        const int dz = abs(z1 - z0);
        
        const int sx = (x0 < x1) ? 1 : -1;
        const int sy = (y0 < y1) ? 1 : -1;
        const int sz = (z0 < z1) ? 1 : -1;
        
        const int dm = max3(dx, dy, dz);
        int x = x0, y = y0, z = z0;
        int idx = 0;
        
        #pragma unroll 1
        if (dm == dx) {
            int p1 = 2 * dy - dx;
            int p2 = 2 * dz - dx;
            
            // Pre-compute bounds check
            const bool x_valid = (x >= 0 && x < map_size);
            const bool y_valid = (y >= 0 && y < map_size);
            const bool z_valid = (z >= 0 && z < map_size);
            
            if (x_valid && y_valid && z_valid) {
                trajectory[idx * 3] = x;
                trajectory[idx * 3 + 1] = y;
                trajectory[idx * 3 + 2] = z;
                idx++;
            }
            
            #pragma unroll 4
            for (int i = 0; i < dx && idx < max_pts_per_ray; i++) {
                if (p1 >= 0) { y += sy; p1 -= 2 * dx; }
                if (p2 >= 0) { z += sz; p2 -= 2 * dx; }
                x += sx;
                p1 += 2 * dy;
                p2 += 2 * dz;
                
                if (x >= 0 && x < map_size && 
                    y >= 0 && y < map_size && 
                    z >= 0 && z < map_size) {
                    trajectory[idx * 3] = x;
                    trajectory[idx * 3 + 1] = y;
                    trajectory[idx * 3 + 2] = z;
                    idx++;
                }
            }
        } else if (dm == dy) {
            // Similar optimizations for dy dominant case
            int p1 = 2 * dx - dy;
            int p2 = 2 * dz - dy;
            
            if (x >= 0 && x < map_size && 
                y >= 0 && y < map_size && 
                z >= 0 && z < map_size) {
                trajectory[idx * 3] = x;
                trajectory[idx * 3 + 1] = y;
                trajectory[idx * 3 + 2] = z;
                idx++;
            }
            
            #pragma unroll 4
            for (int i = 0; i < dy && idx < max_pts_per_ray; i++) {
                if (p1 >= 0) { x += sx; p1 -= 2 * dy; }
                if (p2 >= 0) { z += sz; p2 -= 2 * dy; }
                y += sy;
                p1 += 2 * dx;
                p2 += 2 * dz;
                
                if (x >= 0 && x < map_size && 
                    y >= 0 && y < map_size && 
                    z >= 0 && z < map_size) {
                    trajectory[idx * 3] = x;
                    trajectory[idx * 3 + 1] = y;
                    trajectory[idx * 3 + 2] = z;
                    idx++;
                }
            }
        } else {
            // Similar optimizations for dz dominant case
            int p1 = 2 * dx - dz;
            int p2 = 2 * dy - dz;
            
            if (x >= 0 && x < map_size && 
                y >= 0 && y < map_size && 
                z >= 0 && z < map_size) {
                trajectory[idx * 3] = x;
                trajectory[idx * 3 + 1] = y;
                trajectory[idx * 3 + 2] = z;
                idx++;
            }
            
            #pragma unroll 4
            for (int i = 0; i < dz && idx < max_pts_per_ray; i++) {
                if (p1 >= 0) { x += sx; p1 -= 2 * dz; }
                if (p2 >= 0) { y += sy; p2 -= 2 * dz; }
                z += sz;
                p1 += 2 * dx;
                p2 += 2 * dy;
                
                if (x >= 0 && x < map_size && 
                    y >= 0 && y < map_size && 
                    z >= 0 && z < map_size) {
                    trajectory[idx * 3] = x;
                    trajectory[idx * 3 + 1] = y;
                    trajectory[idx * 3 + 2] = z;
                    idx++;
                }
            }
        }
        
        *length = idx;
    }

    __global__ void ray_casting_kernel_3d(
        const int *__restrict__ source_pts,
        const int *__restrict__ target_pts,
        int *__restrict__ trajectory_pts,
        int *__restrict__ trajectory_lengths,
        const int num_rays,
        const int map_size,
        const int max_pts_per_ray) {
        
        const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (ray_idx >= num_rays) return;
        
        const int src_x = source_pts[0];
        const int src_y = source_pts[1];
        const int src_z = source_pts[2];
        const int tgt_x = target_pts[ray_idx * 3];
        const int tgt_y = target_pts[ray_idx * 3 + 1];
        const int tgt_z = target_pts[ray_idx * 3 + 2];
        
        bresenham_line_3d(
            src_x, src_y, src_z,
            tgt_x, tgt_y, tgt_z,
            &trajectory_pts[ray_idx * max_pts_per_ray * 3],
            &trajectory_lengths[ray_idx],
            map_size,
            max_pts_per_ray
        );
    }
    """
    
    # Compile kernel with optimization flags
    mod = SourceModule(kernel_code, options=['-O3'])
    ray_casting_kernel = mod.get_function("ray_casting_kernel_3d")
    
    # Configure kernel launch parameters
    block_size = 256
    grid_size = (num_rays + block_size - 1) // block_size
    
    # Launch kernel with streamed execution
    stream = cuda.Stream()
    ray_casting_kernel(
        source_pts,
        target_pts,
        trajectory_pts,
        trajectory_lengths,
        np.int32(num_rays),
        np.int32(map_size),
        np.int32(max_pts_per_ray),
        block=(block_size, 1, 1),
        grid=(grid_size, 1),
        stream=stream
    )
    
    # Process results efficiently using GPU operations
    mask = torch.arange(max_pts_per_ray, device=device)[None, :] < trajectory_lengths[:, None]
    mask = mask.unsqueeze(-1).expand(-1, -1, 3)
    results = trajectory_pts[mask].view(-1, 3)

    return results.to(torch.long)


def bresenham3D_warp(pts_source, pts_target, map_size):
    """
    Warp implementation of Bresenham 3D raycasting.
    """
    device = pts_source.device
    
    # Ensure inputs are on the correct device for Warp (cuda:0 usually)
    # Warp expects 'cuda:0' or 'cpu'.
    
    wp_device = wp.get_device("cuda:0") # Assuming single GPU for now
    
    # Convert torch tensors to warp arrays
    # Note: Warp can wrap torch tensors directly if they are contiguous and on cuda
    
    pts_source_int = pts_source.int().contiguous()
    pts_target_int = pts_target.int().contiguous()
    
    num_rays = pts_target.shape[0]
    max_pts_per_ray = map_size * 3 # Conservative estimate
    
    # Allocate outputs
    trajectory_pts = torch.zeros((num_rays, max_pts_per_ray, 3), dtype=torch.int32, device=device)
    trajectory_lengths = torch.zeros(num_rays, dtype=torch.int32, device=device)
    
    # Wrap in Warp
    wp_source = wp.from_torch(pts_source_int)
    wp_target = wp.from_torch(pts_target_int)
    wp_traj = wp.from_torch(trajectory_pts)
    wp_lens = wp.from_torch(trajectory_lengths)
    
    # Launch kernel
    wp.launch(
        kernel=bresenham3D_kernel,
        dim=num_rays,
        inputs=[wp_source, wp_target, wp_traj, wp_lens, map_size, max_pts_per_ray],
        device=wp_device
    )
    
    # Filter results
    # Create a mask for valid points
    mask = torch.arange(max_pts_per_ray, device=device)[None, :] < trajectory_lengths[:, None]
    mask = mask.unsqueeze(-1).expand(-1, -1, 3)
    results = trajectory_pts[mask].view(-1, 3)
    
    return results.long()

def scanned_pts_to_idx_3D(pts_target, range_gt, voxel_size_gt, map_size=256):
    """
    Params:
        pts_target: [num_env, num_pts, 3], list of torch.tensor, target points by back-projection
        range_gt: [num_env, 6], (x_min, y_min, z_min, x_max, y_max, z_max) of N_gt
        voxel_size_gt: [num_env, 3]

    Return:
        pts_target_idxs: list of (num_valid_pts_idx, 3)
    """
    num_env = len(pts_target)

    # range_gt stores min bounds first, followed by max bounds.
    xyz_min_voxel = range_gt[:, 0:3] - 0.5 * voxel_size_gt
    xyz_max_voxel = range_gt[:, 3:6] + 0.5 * voxel_size_gt

    pts_target_idxs = []
    for env_idx in range(num_env):
        # Convert current environment points to torch tensor
        pts_env = pts_target[env_idx]
        
        if pts_env.shape[0] == 0:
            pts_target_idxs.append(torch.empty((0, 3), dtype=torch.long, device=range_gt.device))
            continue

        # Convert to indices
        pts_target_idx = torch.floor(
            (pts_env - xyz_min_voxel[env_idx]) / voxel_size_gt[env_idx]
        ).long()

        # Bounds checking masks
        bound_mask = (xyz_max_voxel[env_idx] > pts_env) & (pts_env > xyz_min_voxel[env_idx])
        bound_mask = torch.all(bound_mask, dim=-1)  # [num_pts]

        valid_pts = pts_target_idx[bound_mask]

        if len(valid_pts) == 0:
            pts_target_idxs.append(torch.empty((0, 3), dtype=torch.long, device=range_gt.device))
            continue

        # Unique and clip
        valid_pts = torch.unique(valid_pts, dim=0)
        valid_pts = torch.clamp(valid_pts, min=0, max=map_size-1)
        pts_target_idxs.append(valid_pts)

    return pts_target_idxs


def pose_coord_to_idx_3D(poses, range_gt, voxel_size_gt, map_size=256, if_col=False):
    """
    Accelerated 3D version of pose coordinate to index conversion
    
    Params:
        poses: [num_step, 3], x-y-z pose
        range_gt: [num_env, 6], (x_min, y_min, z_min, x_max, y_max, z_max) of N_gt
        map_size: int, size of the voxel grid (default: 256)
    
    Return:
        poses_idx: [num_env, 3]
    """
    # Extract minimum bounds for each dimension
    x_min = range_gt[:, 0]  # [num_env]
    y_min = range_gt[:, 1]  # [num_env]
    z_min = range_gt[:, 2]  # [num_env]
    
    # Stack minimum bounds
    xyz_min = torch.stack([x_min, y_min, z_min], dim=-1)  # [num_env, 3]
    
    # Calculate voxel boundaries with offset
    xyz_min_voxel = xyz_min - 0.5 * voxel_size_gt  # [num_env, 3]
    
    assert poses.shape[1] == 3, f"Invalid poses shape: {poses.shape}"
    poses_idx = ((poses - xyz_min_voxel) / voxel_size_gt).floor().long()

    if if_col:
        # for collision check
        poses_idx[(poses_idx < 0).any(dim=-1)] = -1
        poses_idx[(poses_idx > map_size-1).any(dim=-1)] = -1
    return poses_idx


def grid_occupancy_tri_cls(grid_prob, threshold_occu=0.5, threshold_free=0.0, return_tri_cls_only=False):
    """
    Params:
        grid_prob: [num_env, X, Y, Z], from self.grid_backproj[..., 3]

    Return:
        grid_occupancy: [num_env, X, Y, Z], voxel value among {0/1}. 0: free/unknown, 1: occupied
        grid_tri_cls: [num_env, X, Y, Z], voxel value among {-1/0/1}. -1: free, 0: unknown, 1: occupied
    """
    grid_occupancy = (grid_prob > threshold_occu).to(torch.float32)
    grid_free = (grid_prob < threshold_free).to(torch.float32)

    grid_tri_cls = grid_occupancy - grid_free   # element value: {-1, 0, 1}
    if return_tri_cls_only:
        return grid_tri_cls
    else:
        return grid_occupancy, grid_tri_cls


def get_all_urdf_paths(urdf_dir: str) -> list[str]:
    """
    Get all URDF file paths from the specified directory.
    
    Args:
        urdf_dir: Directory containing URDF files
        
    Returns:
        List of absolute paths to URDF files, sorted alphabetically
    """
    import os
    import glob
    
    if not os.path.exists(urdf_dir):
        print(f"[Warning] URDF directory not found: {urdf_dir}")
        return []
        
    # Search for .urdf files
    pattern = os.path.join(urdf_dir, "*.urdf")
    urdf_files = glob.glob(pattern)
    
    # Sort to ensure deterministic order matching scene IDs
    urdf_files.sort()
    
    return urdf_files


def backproject_depth_to_world(depth, camera_pos_w, camera_quat_w, fov=90.0, width=64, height=64, intrinsics: torch.Tensor | None = None):
    """
    Backproject depth image to 3D points in world frame.
    
    Args:
        depth: [num_envs, H, W]
        camera_pos_w: [num_envs, 3]
        camera_quat_w: [num_envs, 4] (w, x, y, z)
        fov: Field of view in degrees
        width: Image width
        height: Image height
        intrinsics: Optional [num_envs, 3, 3] intrinsic matrices from the camera sensor
        
    Returns:
        points_w: [num_envs, H, W, 3]
    """
    device = depth.device
    num_envs = depth.shape[0]
    height, width = depth.shape[1], depth.shape[2]
    
    # Intrinsics
    if intrinsics is not None:
        fx = intrinsics[:, 0, 0]
        fy = intrinsics[:, 1, 1]
        cx = intrinsics[:, 0, 2]
        cy = intrinsics[:, 1, 2]
    else:
        # f = W / (2 * tan(FOV / 2))
        # For 90 deg, tan(45) = 1, so f = W / 2 = 32
        f = width / (2 * np.tan(np.deg2rad(fov) / 2))
        fx = fy = torch.full((num_envs,), f, device=device)
        cx = torch.full((num_envs,), width / 2, device=device)
        cy = torch.full((num_envs,), height / 2, device=device)
    
    # Meshgrid
    u, v = torch.meshgrid(torch.arange(width, device=device), torch.arange(height, device=device), indexing='xy')
    u = u.float()
    v = v.float()
    
    # Backproject to Camera Frame
    # x = (u - cx) * z / f
    # y = (v - cy) * z / f
    # z = depth
    
    # Expand for batch
    u = u.unsqueeze(0).expand(num_envs, -1, -1)
    v = v.unsqueeze(0).expand(num_envs, -1, -1)
    
    # Assume ROS optical frame: +Z forward, +X right, +Y down (image v grows downwards)
    z_c = depth
    x_c = (u - cx.view(-1, 1, 1)) * depth / fx.view(-1, 1, 1)
    y_c = (v - cy.view(-1, 1, 1)) * depth / fy.view(-1, 1, 1)
    
    # Stack: [num_envs, H, W, 3]
    points_c = torch.stack([x_c, y_c, z_c], dim=-1)
    
    # Transform to World Frame
    # R * p + t
    
    # Convert quat to rotation matrix
    # Isaac Lab uses (w, x, y, z) convention
    w, x, y, z = camera_quat_w[:, 0], camera_quat_w[:, 1], camera_quat_w[:, 2], camera_quat_w[:, 3]
    
    # R = [1-2(y^2+z^2)  2(xy-zw)      2(xz+yw)]
    #     [2(xy+zw)      1-2(x^2+z^2)  2(yz-xw)]
    #     [2(xz-yw)      2(yz+xw)      1-2(x^2+y^2)]
    
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    xw = x * w
    yw = y * w
    zw = z * w
    
    rot_mat = torch.stack([
        1 - 2 * (yy + zz), 2 * (xy - zw), 2 * (xz + yw),
        2 * (xy + zw), 1 - 2 * (xx + zz), 2 * (yz - xw),
        2 * (xz - yw), 2 * (yz + xw), 1 - 2 * (xx + yy)
    ], dim=-1).reshape(num_envs, 3, 3)
    
    # Apply rotation
    # points_c: [num_envs, H, W, 3]
    # rot_mat: [num_envs, 3, 3]
    # We need to broadcast rot_mat
    
    # Reshape points for matmul
    points_c_flat = points_c.reshape(num_envs, -1, 3) # [num_envs, N, 3]
    
    # points_w = (R @ points_c.T).T + t
    # But with batch: points_w = points_c @ R.T + t
    
    points_w_flat = torch.bmm(points_c_flat, rot_mat.transpose(1, 2)) + camera_pos_w.unsqueeze(1)
    
    points_w = points_w_flat.reshape(num_envs, height, width, 3)
    
    return points_w
