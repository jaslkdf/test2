# DuoCast Modification Changelog

This document serves as a persistent record of the architectural changes we've made to the DuoCast model to prepare it for ablation studies and paper publication.

## 2026-03-08 & 2026-03-09: Architecture Preparation (Stages 1 & 2)

**Goal:** Modify the baseline model to support truncated diffusion residuals, optical flow motion priors, and flexible experiment execution.

### Stage 1: Truncated Diffusion Implementation
**Modifications in `duocast.py` & `run.py`**:
*   Added `--trunc_steps` argument to `run.py` to control diffusion steps via the CLI.
*   Updated `p_sample_loop` and `ddim_sample` in `GaussianDiffusion` to accept `trunc_steps`.
*   Allowed the diffusion model to use the backbone's deterministic prediction (`mu`) as a prior instead of starting from pure noise, focusing generation heavily on high-frequency residuals.
*   *Bugfix (2026-03-09)*: Unlocked the checkpoint saving mechanism in `run.py`. Removed the `epoch > 15` restriction so the model saves a `.pt` checkpoint after *every* epoch to enable safe resume training on SLURM clusters.

### Stage 2: Optical Flow Motion Prior
**Modifications in `models/optical_flow.py` & `duocast.py` & `run.py`**:
*   Added `--use_optical_flow` argument to `run.py`.
*   Created `OpticalFlowExtractor` using OpenCV's `calcOpticalFlowFarneback` to compute dense flow vectors dynamically on CPU.
*   In `duocast.py`, if optical flow is enabled, the flow fields `(B, T_in, 2, H, W)` are concatenated with the original frames `frames_in` along the channel dimension.
*   Padded `backbone_output` channels with zeros to match the extended contexts before feeding them to the `ContextNet` module.

### Stage 3: True Spatio-Temporal Mamba (Hybrid B+C) 
**Modifications in `duocast.py` & `run.py`**:
*   Added `--use_mamba` argument to `run.py`.
*   Implemented `TrueSpatioTemporalMambaBlock` in `duocast.py` which unrolls the feature map to explicitly scan the sequence on the Spatial axis `(H*W)` and the Temporal axis `T` bi-directionally.
*   *Optimization*: Implemented Parameter/Weight Sharing in the Batch dimension using `torch.flip` to reduce the independent Mamba module count from 4 to 2, heavily optimizing VRAM usage.
*   Replaced the bottleneck `ConvGRUCell` in the conditional `ContextNet` module with pure Mamba blocks to overcome RNN sequence length degradation and speed up the prediction loop.
*   Replaced the 3D `TemporalAttention` mechanisms in the diffusion `Unet` blocks with the new Mamba blocks.
*   *Bugfix (2026-03-16)*: Fixed a critical argument omission where `get_model` swallowed the `--use_mamba` flag, causing `ContextNet` to default to False (GRU).

### Planned Next Steps:
*   **Stage 4**: Introduce Adaptive Weighted Loss to penalize under-prediction of extreme weather events (Arg: `--use_weighted_loss`).
