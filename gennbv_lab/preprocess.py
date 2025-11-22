import os
import glob
import argparse
import numpy as np
import torch
import open3d as o3d
import time
from tqdm import tqdm

def create_urdf(obj_path, urdf_path, scale=1.0):
    """
    Creates a simple URDF file wrapping the OBJ file.
    """
    obj_filename = os.path.basename(obj_path)
    name = os.path.splitext(obj_filename)[0]
    
    urdf_content = f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <origin rpy="0 0 0" xyz="0 0 0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{obj_filename}" scale="{scale} {scale} {scale}"/>
      </geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{obj_filename}" scale="{scale} {scale} {scale}"/>
      </geometry>
    </collision>
  </link>
</robot>
"""
    with open(urdf_path, 'w') as f:
        f.write(urdf_content)

def voxelize_mesh(mesh, voxel_size=0.1, grid_dim=64):
    """
    Voxelizes the mesh and returns a grid tensor [X, Y, Z, 4].
    Channels: x, y, z, occupancy
    """
    # Scale mesh to fit in grid if necessary, or assume it's already normalized
    # Here we assume the mesh is already in the correct scale/units (meters)
    
    # Create voxel grid
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh, voxel_size=voxel_size)
    
    # Get voxels
    voxels = voxel_grid.get_voxels()
    
    # Initialize grid tensor
    # We need to define the bounds. 
    # The original code expects a fixed grid size (e.g. 64x64x64)
    # We center the grid around the mesh center.
    
    center = mesh.get_center()
    min_bound = center - (grid_dim * voxel_size) / 2
    
    grid_tensor = torch.zeros((grid_dim, grid_dim, grid_dim, 4), dtype=torch.float32)
    
    # Fill coordinates
    for x in range(grid_dim):
        for y in range(grid_dim):
            for z in range(grid_dim):
                # Physical coordinate of the voxel center
                pos = min_bound + np.array([x, y, z]) * voxel_size + voxel_size / 2
                grid_tensor[x, y, z, 0] = pos[0]
                grid_tensor[x, y, z, 1] = pos[1]
                grid_tensor[x, y, z, 2] = pos[2]
                
    # Fill occupancy
    # This is slow in Python, but correct. 
    # A faster way is to iterate over the sparse voxels from Open3D
    
    for voxel in voxels:
        idx = voxel.grid_index
        # Open3D grid index might not match our centered grid index
        # We need to map Open3D voxel center to our grid index
        
        # Open3D origin
        origin = voxel_grid.origin
        
        # Voxel center in world
        pt = origin + idx * voxel_size + voxel_size / 2
        
        # Map to our grid index
        our_idx = np.floor((pt - min_bound) / voxel_size).astype(int)
        
        if np.all(our_idx >= 0) and np.all(our_idx < grid_dim):
            grid_tensor[our_idx[0], our_idx[1], our_idx[2], 3] = 1.0
            
    return grid_tensor

def main():
    parser = argparse.ArgumentParser(description="Preprocess OBJ files for GenNBV")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing .obj files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output .urdf and .pt files")
    parser.add_argument("--voxel_size", type=float, default=0.1, help="Voxel size in meters")
    parser.add_argument("--grid_dim", type=int, default=64, help="Grid dimension (e.g. 64 for 64x64x64)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    urdf_dir = os.path.join(args.output_dir, "urdf")
    gt_dir = os.path.join(args.output_dir, "gt")
    os.makedirs(urdf_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    obj_files = glob.glob(os.path.join(args.input_dir, "*.obj"))
    if not obj_files:
        print(f"No .obj files found in {args.input_dir}")
        return

    grid_list = []
    metrics_list = []
    
    print(f"Found {len(obj_files)} OBJ files. Processing...")
    
    start_time = time.time()
    
    for obj_path in tqdm(obj_files):
        obj_start = time.time()
        # 1. Generate URDF
        obj_filename = os.path.basename(obj_path)
        name = os.path.splitext(obj_filename)[0]
        urdf_path = os.path.join(urdf_dir, f"{name}.urdf")
        
        # Copy OBJ to urdf dir because URDF expects mesh in relative path or same dir
        # Actually, standard practice is to keep obj in a meshes folder, but for simplicity we can copy it
        # or just reference it. If we reference it, the path must be correct relative to where URDF is loaded.
        # Here we assume the user will structure it correctly. 
        # For safety, let's create the URDF referencing the OBJ in the same folder, 
        # and the user should copy the OBJ there too.
        
        create_urdf(obj_path, urdf_path)
        
        # 2. Generate Voxel Grid
        mesh = o3d.io.read_triangle_mesh(obj_path)
        # Normalize mesh to unit sphere or box if needed? 
        # The original code seems to handle various scales, but usually normalization is good.
        # For now, we assume the input OBJ is already at the desired scale.
        
        grid_tensor = voxelize_mesh(mesh, voxel_size=args.voxel_size, grid_dim=args.grid_dim)
        grid_list.append(grid_tensor)
        
        obj_end = time.time()
        metrics_list.append({
            "name": name,
            "time": obj_end - obj_start,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles)
        })

    # Stack all grids
    # [num_scene, X, Y, Z, 4]
    all_grids = torch.stack(grid_list)
    
    save_path = os.path.join(gt_dir, "train_houses3k_grid_gt.pt")
    torch.save(all_grids, save_path)
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / len(obj_files) if obj_files else 0
    
    # Save metrics to JSON
    import json
    metrics_data = {
        "total_time": total_time,
        "avg_time_per_object": avg_time,
        "num_objects": len(obj_files),
        "details": metrics_list
    }
    metrics_path = os.path.join(args.output_dir, "preprocess_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=4)
    
    print(f"Saved aggregated grid GT to {save_path}")
    print(f"Saved URDFs to {urdf_dir}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Total processing time: {total_time:.2f}s")
    print(f"Average time per object: {avg_time:.4f}s")
    print("Please remember to copy your .obj files to the 'urdf' directory so the URDFs can find them!")

if __name__ == "__main__":
    main()
