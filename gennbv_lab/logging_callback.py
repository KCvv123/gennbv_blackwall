import os
import torch
import numpy as np
import trimesh
from stable_baselines3.common.callbacks import BaseCallback
from skimage import measure

class ReconstructionCallBack(BaseCallback):
    """
    Callback for logging reconstruction metrics and saving meshes/voxel grids.
    Matches original GenNBV ReconstructionCallBack functionality.
    """
    def __init__(self, verbose=0, save_path=None, log_freq=1000):
        super(ReconstructionCallBack, self).__init__(verbose)
        self.save_path = save_path
        self.log_freq = log_freq
        self.best_coverage = 0.0

    def _on_step(self) -> bool:
        # Log metrics every log_freq steps
        if self.n_calls % self.log_freq == 0:
            env = self.training_env.envs[0].env # Unwrap VecEnv -> GenNBVEnv
            
            # 1. Log Coverage Ratio
            if hasattr(env, 'get_coverage_ratio'):
                coverage_ratio = env.get_coverage_ratio().mean().item()
                self.logger.record("reconstruction/coverage_ratio", coverage_ratio)
                
                if coverage_ratio > self.best_coverage:
                    self.best_coverage = coverage_ratio
                    if self.verbose > 0:
                        print(f"New best coverage: {self.best_coverage:.4f}")

            # 2. Log Occupancy Grid Stats
            if hasattr(env, 'prob_grid'):
                # prob_grid is (num_envs, 20, 20, 20)
                # Calculate mean probability of occupancy
                mean_prob = torch.sigmoid(env.prob_grid).mean().item()
                self.logger.record("reconstruction/mean_prob", mean_prob)
                
                # Calculate percentage of known space (prob != 0.5 approx)
                # Log-odds 0 is prob 0.5. 
                # Known space: abs(log_odds) > threshold
                known_ratio = (torch.abs(env.prob_grid) > 0.1).float().mean().item()
                self.logger.record("reconstruction/known_ratio", known_ratio)

            # 3. Save Mesh/Voxel Grid (Optional - expensive)
            # Only save if explicitly requested or at specific intervals
            if self.save_path and self.n_calls % (self.log_freq * 10) == 0:
                self._save_reconstruction(env)

        return True

    def _save_reconstruction(self, env):
        """Save the first environment's reconstruction as a mesh."""
        try:
            # Get the probability grid of the first env
            prob_grid = env.prob_grid[0].cpu().numpy() # (20, 20, 20)
            
            # Convert log-odds to probability
            prob_vol = 1 / (1 + np.exp(-prob_grid))
            
            # Marching Cubes to generate mesh
            # Threshold at 0.5
            verts, faces, normals, values = measure.marching_cubes(prob_vol, level=0.5)
            
            # Save mesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
            save_file = os.path.join(self.save_path, f"recon_step_{self.n_calls}.ply")
            mesh.export(save_file)
            
            if self.verbose > 0:
                print(f"Saved reconstruction mesh to {save_file}")
                
        except Exception as e:
            if self.verbose > 0:
                print(f"Failed to save reconstruction: {e}")
