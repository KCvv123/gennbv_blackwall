# Debug Notes for GenNBV (Isaac Lab)

Summary of current working debug setup and issues found while aligning with the original GenNBV (Isaac Gym) camera/voxel pipeline.

## Working Baseline (single env, for signal)
- Single env (`debug_nbv.py` sets `scene.num_envs = 1`).
- Env origin forced to 0 for alignment.
- House confirmed at origin (pose: position (0,0,0), quaternion identity).
- Camera (Isaac Lab/Hydra):
  - Resolution: 64 x 64
  - Focal length: 32.0, horizontal_aperture: 45.0 (~70° HFOV; widened from 32 while keeping far=20 to reduce misses)
  - Clipping range: 0.1 .. 20.0, `max_depth_distance = 20.0`
  - Offset on drone: pos (0, 0, 0.2), rot (0, 0, 1, 0) (face down in ROS convention)
  - At reset: camera positioned from drone+offset and `set_world_poses_from_view(eyes=cam_pos_w, targets=center_world)` to look at voxel center (gated by `use_reset_lookat`, defaults to True; auto-turns off after `lookat_disable_step=1000` steps unless you override).
- Drone init: position (0,0,3.0), pitch -90 deg (looking down).
- With the above (and when forcing look-at), depth is finite and ProbGrid/ScannedGT accumulate; free camera without look-at often sees far plane and misses the voxel box.

## Original GenNBV (Isaac Gym) reference
- Camera: 320x240 or 400x400, horizontal FOV ~90°, near=0.001, far=2e6, offset 0.1 m on base_link, pitch -90°, z ~10.1.
- Free camera following the drone; initial view already covers the house/voxel grid.

## Issues observed
- When using Isaac Lab/Hydra with original-like FOV/far plane, depth saturates to far plane (all 1000 or 5), no hits.
- When camera follows the drone without forced look-at, hits become sparse or zero (ProbGrid only a few voxels, ScannedGT = 0); depth often near the far plane.
- Forced look-at voxel center gives many hits (previously in_bounds_pts ~114), confirming the pipeline works; problem is alignment/initial view.

## Recommended current plan (for training signal)
1) Use the working baseline above: single env, 64x64, fx=64, near/far 0.1..20, camera looks at voxel center on reset, house at origin. Verify coverage > 0.
2) Train baseline with this constraint to get non-zero coverage/reward.
3) Gradually relax: keep reset look-at but let camera follow drone during rollout; then remove look-at once hits remain > 0.
4) For multiple objects: ensure their coordinates fall inside the voxel box or widen FOV/far range accordingly; the pipeline itself is general.

## Reset look-at gate (how to loosen the constraint)
- Config knobs (in `gennbv_lab/env/gennbv_config.py`):
  - `use_reset_lookat` (bool, default True): if True, `_reset_idx` points camera to voxel center.
  - `lookat_disable_step` (int, default 1000): after this many env steps, the reset look-at is auto-disabled. Set 0 to never disable. Reduce to loosen earlier; increase to keep it longer.
- Runtime behavior (in `gennbv_lab/env/gennbv_env.py`):
  - `global_step_count` accumulates in `step()`.
  - When `use_reset_lookat` is True and `global_step_count >= lookat_disable_step > 0`, it prints an info log and flips `use_reset_lookat` to False.
  - Once False, resets keep camera facing down (no forced target), avoiding abrupt re-aim.
- Suggested staging:
  1) Start with defaults (True, 1000) to ensure early coverage signal.
  2) If you want faster freedom, set `lookat_disable_step` lower (e.g., 500) or set `use_reset_lookat=False` to remove it entirely.
  3) If training stays unstable after disabling, consider keeping it on longer (raise the threshold) or only relax after a saved checkpoint.

## Multi-env alignment
- Coverage now subtracts `env_origins` when mapping depth points to voxel indices, restoring the original per-env local frame convention. In single-env (env_origins=0) this is no-op; in multi-env it prevents voxel misalignment.
- House recenter debug translation is removed (pose still printed), so assets stay at their authored transforms.

## Notes
- Debug cube (5 m at (0,0,2.5)) is currently disabled in `debug_nbv.py` (set `DEBUG_CUBE=False`).
- Excessive far plane or wide FOV in Hydra can push depth to far plane; prefer tighter near/far and reasonable height to keep objects in view.
- Free camera (no look-at) with current params still tends to miss the voxel box; keep the look-at-at-reset constraint for now to ensure coverage before relaxing.
