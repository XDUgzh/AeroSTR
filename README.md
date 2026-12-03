# AeroSTR: Metric UAV Depth Calibration via Geometric Priors and View-Conditioned 3D Structure Transport

Official implementation, evaluation scripts, verified benchmark tables, split manifests, and pre-trained Stage-II weights for **AeroSTR** (*International Journal of Applied Earth Observation and Geoinformation*, submitted).

**Authors:** Zhenghui Guo¹, Wei Sun¹\*, Ruofei He², Yuanchao Ma²  
¹ School of Aerospace Science and Technology, Xidian University, Xi'an 710071, China  
² 365th Research Institute, Northwestern Polytechnical University, Xi'an 710072, China  
\* Corresponding author: `wsun@xidian.edu.cn`

---

## Overview

AeroSTR decouples training-free metric geometric scale recovery from lightweight view-conditioned 3D structure transport (278,897 trainable parameters):
- **Stage I (`AeroSTR-Geo`)** uses frozen pre-trained monocular depth and SuperPoint/LightGlue feature tracks under posed four-frame causal windows to align global scale (photometric scale calibration or track-anchored Huber-IRLS) and diffuse quality-weighted anchor residuals into a metric prior $D_t^{\mathrm{geo}}$.
- **Stage II (`AeroSTRV2`)** re-anchors multi-scale image features, a quarter-resolution narrow-band epipolar cost volume ($\pm 9\%$), and an outlier-aware 3D $k$-NN anchor graph on $D_t^{\mathrm{geo}}$, applying unlimited-range bilateral attention and **Canonical Stage-I Scale Lock** ($\widehat D_t = D_t^{\mathrm{geo}}\exp(r_t)$, zero mean log-shift) so global metric scale is preserved while local 3D geometry is refined.

### Key Results Summary (Full CSVs in `results/`)

| Benchmark | Split / Protocol | Stage-I (`AeroSTR-Geo`) | Full `AeroSTR` (3-seed) |
|---|---|---:|---:|
| **UAVScenes** (5,538 frames) | 4-site leave-one-site-out | `0.05080` AbsRel | **`0.04941` AbsRel** ($-2.7\%$, 95\% CI $[-0.00241, -0.00047]$) |
| **UseGeo** (828 frames) | Zero-shot official depth | `0.01812` AbsRel | **`0.01705` AbsRel** |
| **UseGeo 3D Point Clouds** | 0.5 m tolerance (visible LiDAR) | `0.6462` $F_{0.5}$ / `0.5909` m | **`0.6874` $F_{0.5}$ / `0.5457` m** |
| **Mid-Air** (713 frames) | Zero-shot 8 trajectories | `0.12036` ShapeMAE | **`0.11430` ShapeMAE** ($-5.0\%$) |
| **TartanAir V2** (2,912 frames) | Zero-shot 5 environments | `0.25277` AbsRel | **`0.24188` AbsRel** ($-4.3\%$) |
| **UseGeo + Depth Pro** | Zero-shot collapsed backbone | — | **`0.05928` AbsRel** (vs. raw `0.95717`) |

---

## Repository Structure

```text
AeroSTR/
├── src/
│   ├── aerostr/               # Core Stage-I/II modules, trainer, evaluator & controls
│   ├── stage1_training_free/  # Standalone Stage-I prior scripts
│   └── tools/                 # Dataset wrappers & 3D geometry/point-cloud evaluation tools
├── tests/                     # Unit and invariance tests (scale lock, positive depth, transport)
├── checkpoints/
│   ├── UAVScenes_full_refit/  # Pre-trained full-UAVScenes checkpoints (seeds 17, 29, 43)
│   └── SHA256SUMS.txt         # Checksums for checkpoint files
├── manifests/                 # Four-fold split definitions & dataset target selection configs
├── results/                   # SHA-256 verified summary & per-flight/per-block CSV tables
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/
```

Point `--root` (or environment variable `AEROSTR_ROOT`) to a local data folder formatted per `manifests/splits.json`. Third-party datasets (**UAVScenes**, **UseGeo**, **Mid-Air**, **TartanAir V2**) and frozen external backbones (**UniDepthV2**, **Depth Pro**, **SuperPoint/LightGlue**) must be obtained from their respective official repositories under their original academic licenses. `DepthCov` components were adapted solely for non-commercial academic evaluation.
