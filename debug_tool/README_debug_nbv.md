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
  - At reset: camera positioned from drone+offset and `set_world_poses_from_view(eyes=cam_pos_w, targets=center_world)` to look at voxel center (gated by `use_reset_lookat`, defaults to True; auto-turns off after `lookat_disable_step=5000` steps unless you override).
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
  - `lookat_disable_step` (int, default 5000): after this many env steps, the reset look-at is auto-disabled. Set 0 to never disable. Reduce to loosen earlier; increase to keep it longer.
- Runtime behavior (in `gennbv_lab/env/gennbv_env.py`):
  - `global_step_count` accumulates in `step()`.
  - When `use_reset_lookat` is True and `global_step_count >= lookat_disable_step > 0`, it prints an info log and flips `use_reset_lookat` to False.
  - Once False, resets keep camera facing down (no forced target), avoiding abrupt re-aim.
- Suggested staging:
  1) Start with defaults (True, 5000) to ensure early coverage signal.
  2) If you want faster freedom, set `lookat_disable_step` lower (e.g., 1000 or 500) or set `use_reset_lookat=False` to remove it entirely.
  3) If training stays unstable after disabling, consider keeping it on longer (raise the threshold) or only relax after a saved checkpoint.

## Multi-env alignment
- Coverage now subtracts `env_origins` when mapping depth points to voxel indices, restoring the original per-env local frame convention. In single-env (env_origins=0) this is no-op; in multi-env it prevents voxel misalignment.
- Houses are now spawned with `translation=env_origin[i]` to align assets with each environment origin (InteractiveScene does not offset manual spawns automatically).
- House recenter debug translation is removed (pose still printed), so assets stay at their authored transforms.

## Issue log & trade-offs (Hydra vs original Gym)
- Depth飽和（根因：Hydra + 90° FOV + 超大 far_plane）：Depth 全落遠平面 → coverage=0。處理：收窄 near/far 到 0.1..20、縮 FOV（現為 ~70°），並在 reset 用 look-at。Trade-off：視野較窄、遠距離內容不可見，偏離原版 90°/2e6 設定。
- 視角/對準：無 look-at 時常 miss 盒子 → coverage 掉到 0。處理：`use_reset_lookat=True`，`lookat_disable_step=5000`，重置對準體素中心，之後自動關閉。Trade-off：早期有環境干預，偏離原版，但可調門檻或關閉。
- 多環境座標錯位：House 沒跟 env_origin 走，drone/camera + env_origin，導致 Targets=1/Rays=9。處理：spawn House 時附帶 `translation=env_origin[i]`，coverage 計算已扣 env_origin。Trade-off：無（這是正確對齊）。
- recenter debug：曾有 recenter House 的 debug 分支，易改變分佈。處理：移除平移，只保留姿態列印。Trade-off：保持資產原樣。
- PPO 高 KL / 高裁剪：KL≈0.25，clip_fraction≈0.57，entropy/std 偏高，重置後 coverage 掉到 0 再慢慢回升。處理建議：暫停訓練，小幅降 lr 或 clip_range、保留 max_grad_norm，必要時延長 reset look-at；FOV 可再小幅放寬（far 仍 20）。Trade-off：收斂較慢，但避免空轉。
- 視覺證據：最新 debug 單環境（房子對齊後）coverage ≈0.0131，depth 非飽和；多環境訓練時在無 look-at 輔助下仍有 Targets/Rays>0（見訓練 log），但覆蓋率仍低。可視化輸出存於 `debug_tool/output/`（例如 `rgb_step0_env0.png`）。
- 訓練穩定性：PPO 目前下調 lr 至 5e-5、clip_range/clip_range_vf 至 0.15，target_kl=0.02，並新增回呼紀錄 coverage/mean_prob/known_ratio 到 logger（每 1000 step）。目的：降低 KL/裁剪爆高，方便追蹤 coverage 走勢。

## 快速復現提示
- 單環境 debug：`docker run ... debug_tool/debug_nbv.py`（已用 -i）。確認 depth 非全遠平面，coverage > 0。
- 多環境訓練：確保使用目前程式（House 隨 env_origin 對齊），如需穩定訊號可延長 look-at；若 KL 偏高，先調 lr/clip_range 再跑。***

## Notes
- Debug cube (5 m at (0,0,2.5)) is currently disabled in `debug_nbv.py` (set `DEBUG_CUBE=False`).
- Excessive far plane or wide FOV in Hydra can push depth to far plane; prefer tighter near/far and reasonable height to keep objects in view.
- Free camera (no look-at) with current params still tends to miss the voxel box; keep the look-at-at-reset constraint for now to ensure coverage before relaxing.
