# DEPTH_Recon3D_NeRF

**Phase 2 item `NeuralRadianceFields` - S-verification (works + converges on simple data) on KITTI tracking 0005 (100 frames)**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| NeuralRadianceFields | M02 state_spatial.reconstruction_3d | self_supervised (photometric reconstruction) | from_scratch | pass | 20.874 mean over 6 seeds (range 20.173 - 21.539) |

## Method

A small NeRF (positional encoding 10 / 4 bands, MLP 6 x 192, 64 disparity-linear samples on [2, 80] m, no fine network) fitted to 90 frames at 310 x 94 with camera poses from the OXTS track and the KITTI calibration (no SfM). Value = mean test PSNR over the 10 held-out frames; minimum = PSNR of the mean training image; the PSNR of copying the nearest training frame is in the details. A forward-driving sequence is a hard case for NeRF; this is an S-run, not a reconstruction benchmark.

Paper: Mildenhall et al., NeRF (arXiv:2003.08934)

## Results (KITTI tracking sequence 0005, frames 0-99 (left colour camera, Velodyne, OXTS), every 10th frame held out)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w4_nerf | 777 | pass | psnr_test_mean | 20.173 | 0.016 -> 0.006 | 0.18 | steps=30000, peak_vram_gb=1.960 |
| w4_nerf_s778 | 778 | pass | psnr_test_mean | 21.127 | 0.016 -> 0.006 | 0.18 | steps=30000, peak_vram_gb=1.960 |
| w4_nerf_s779 | 779 | pass | psnr_test_mean | 21.539 | 0.016 -> 0.006 | 0.18 | steps=30000, peak_vram_gb=1.960 |
| w4_nerf_s780 | 780 | pass | psnr_test_mean | 20.357 | 0.016 -> 0.006 | 0.18 | steps=30000, peak_vram_gb=1.960 |
| w4_nerf_s781 | 781 | pass | psnr_test_mean | 20.942 | 0.016 -> 0.006 | 0.18 | steps=30000, peak_vram_gb=1.960 |
| w4_nerf_s782 | 782 | pass | psnr_test_mean | 21.105 | 0.016 -> 0.006 | 0.18 | steps=30000, peak_vram_gb=1.960 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| w4_nerf_model.pth | w4_nerf | `b8c16095343443651ee9256d33aec97465821fcd91b886fb2c45cfc51d02710e` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python p2_w4.py --method nerf --name w4_nerf --minutes 40
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
