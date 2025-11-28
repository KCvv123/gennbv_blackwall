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

## Issues observed（歷程與現況）
- 90°/超遠 far（原版設定）在 Hydra 會讓深度打到 far plane，畫面全常數 → coverage=0。
- 不強制 look-at 時，射線常打到空處或 far plane：只有少數 voxels 命中，ScannedGT 近乎 0。
- 強制 look-at voxel 中心可讓 hits 大量回來，證實 pipeline OK，問題在視角/對齊。
- 多環境時若不扣 `env_origins`，voxel 對不上；已改回扣除。
- 訓練長跑時曾出現 KL/clip_fraction 爆高（KL~0.25、clip_fraction~0.57），代表 PPO 過度更新；需降 LR/加 target_kl。
- Reset 後 coverage 會掉到很低（甚至 0），若 look-at 已停用，容易又看空 → 需調整 reset 姿態或延長 look-at。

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
- Houses are spawned with `translation=env_origin[i]` to align assets with each environment origin (InteractiveScene does not offset manual spawns automatically).
- House recenter debug translation is removed (pose still printed), so assets stay at their authored transforms.

## Notes
- Debug cube (5 m at (0,0,2.5)) is currently disabled in `debug_nbv.py` (set `DEBUG_CUBE=False`).
- Excessive far plane or wide FOV in Hydra can push depth to far plane; prefer tighter near/far and reasonable height to keep objects in view.
- Free camera (no look-at) with current params still tends to miss the voxel box; keep the look-at-at-reset constraint for now to ensure coverage before relaxing.

## Issue log & trade-offs (Hydra vs original Gym)
- Depth飽和（Hydra + 90° FOV + 超大 far_plane）：深度全落遠平面 → coverage=0。處理：收窄 near/far 到 0.1..20、縮 FOV（現 ~70°），並在 reset 用 look-at。Trade-off：視野較窄、偏離原版 90°/2e6。
- 視角/對準：無 look-at 時常 miss 盒子 → coverage 掉到 0。處理：`use_reset_lookat=True`，`lookat_disable_step=5000`（可再調低），重置對準體素中心，之後自動關閉。Trade-off：早期有干預，可調門檻/關閉。
- 多環座標錯位：House 沒跟 env_origin 走，drone/camera + env_origin → Targets/Rays 極少。處理：spawn House 時附帶 `translation=env_origin[i]`，coverage 計算扣 env_origin。Trade-off：無（正確對齊）。
- recenter debug：曾有 recenter House 的 debug 分支，易改變分佈。處理：移除平移，只保留姿態列印。
- PPO 高 KL / 高裁剪：KL≈0.25、clip_fraction≈0.57，entropy/std 偏高，重置後 coverage 掉到 0 再慢慢回升。處理建議：降 lr、clip_range、設 target_kl，必要時延長 reset look-at；FOV 可小幅放寬（far 仍 20）。Trade-off：收斂較慢，避免空轉。
- 視覺證據：最新 debug 單環 coverage ≈0.0131，深度非飽和；多環訓練時無 look-at 輔助下仍有 Targets/Rays>0，但覆蓋率仍低。可視化輸出存於 `debug_tool/output/`（例如 `rgb_step0_env0.png`）。
- 訓練穩定性：已嘗試將 LR/clip_range 調低並加 target_kl（例如 lr=5e-5、clip_range≈0.15、target_kl=0.02），並在 callback 中記錄 coverage/mean_prob/known_ratio（每 1000 step）以追蹤。

## 待補的可視化/紀錄
- 保留 debug depth/RGB 截圖（`debug_tool/output/`）方便報告。
- 記錄 coverage 曲線、KL/clip_fraction 走勢，說明目前瓶頸（建議開啟 SB3 CSV/TensorBoard logger 並掛載 log 目錄）。
