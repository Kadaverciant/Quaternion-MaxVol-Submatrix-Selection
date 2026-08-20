# QMVSS: Quaternion Maximum-Volume Submatrix Selection with Applications to Multichannel Imaging and Visual Data

This repository contains the code and experimental notebooks for the paper
**"Quaternion Maximum-Volume Submatrix Selection with Applications to Multichannel Imaging and Visual Data"**.

```bibtex
@misc{kliushev2026quaternionmaximumvolumesubmatrixselection,
      title={Quaternion Maximum-Volume Submatrix Selection with Applications to Multichannel Imaging and Visual Data}, 
      author={Vsevolod Kliushev and Junjun Pan and Valentin Leplat},
      year={2026},
      eprint={2606.08175},
      archivePrefix={arXiv},
      primaryClass={math.NA},
      url={https://arxiv.org/abs/2606.08175}, 
}
```

The project studies MaxVol-based low-rank approximation methods for quaternion
matrices.
The main application considered here is quaternion CUR reconstruction
of RGB images, where each pixel is represented as a pure quaternion

```text
0 + R i + G j + B k.
```

The repository also includes experiments on RectMaxVol-based preconditioning for
quaternion least-squares systems and RectMaxVol row selection for motion-capture
trajectory data.

## Overview

The code implements real-valued baselines and quaternion versions of:

- Greedy MaxVol, a two-sided square MaxVol algorithm;
- RectMaxVol, a rectangular row-extension variant;
- GMVA, the alternating h-greedy maximal-volume algorithm;
- Adaptive Block DEIM with an internal one-sided MaxVol selection step;
- Tensor-CUR as an RGB tensor baseline for image reconstruction.

The quaternion algorithms use `numpy-quaternion` arrays and routines from
[`quatica`](https://github.com/vleplat/QuatIca) for quaternion products, QR/QSVD-related computations, and
Newton-Schulz pseudoinverses. For square quaternion cores, the implementation
also uses the standard complex embedding Phi to compute inverses and volume
quantities.

## Requirements

The code was tested on:

- Windows 10;
- Python 3.13.2;
- `uv` 0.6.11.

All Python dependencies are listed in `pyproject.toml` and locked in `uv.lock`.
The most important packages are:

- `numpy`;
- `scipy`;
- `numpy-quaternion`;
- `quatica`;
- `matplotlib`;
- `pandas`;
- `pillow`;
- `seaborn`;
- `scikit-learn`;
- `jupyter`;
- `kagglehub`;
- `tqdm`.

Some experiments are computationally expensive. The high-resolution image
experiments may run for hours and require substantial memory, especially for
large core sizes.

## Before Start

Install the environment with `uv`:

```bash
uv sync
```

## Repository Structure

```text
.
├── max_vol_v2/
│   ├── quat/                           # Quaternion MaxVol-based algorithms
│   │   ├── maxvol.py                   # Greedy MaxVol over H
│   │   ├── rect_maxvol.py              # RectMaxVol over H
│   │   ├── gmva.py                     # Quaternion GMVA
│   │   ├── block_deim.py               # Adaptive quaternion Block DEIM
│   │   └── utils.py                    # Phi embedding, QR pivots, pseudoinverse helpers
│   └── linear/                         # Real-valued reference implementations
│       ├── maxvol.py
│       ├── rect_maxvol.py
│       ├── gmva.py
│       ├── block_deim.py
│       └── utils.py
│
├── max_vol_v3/
│   ├── qcur_competitors_quatica.py     # QMCUR-based algorithms for comparison
│   └── quaternion_maxvol_benchmark.py  # cleaner code version of Greedy MaxVol over H
│
├── rgb_experiments.ipynb             # Main RGB image reconstruction experiments
├── rect_maxvol_applications.ipynb    # RectMaxVol preconditioning and MoCap experiments
├── cur_pictures_forest.ipynb         # CUR reconstruction demo for the forest image
├── cur_pictures_cat.ipynb            # CUR reconstruction demo for the cat image
├── video_coreset_experiments.ipynb   # CUR reconstruction demo for the kittens dance video
│
├── datasets/                         # Local datasets used by notebooks
├── high_resolution_imgs/             # High-resolution input images or videos
├── figs/                             # Generated figures
├── results/                          # Generated numeric results and reconstruction arrays
│
├── pyproject.toml                    # Project metadata and dependencies
├── uv.lock                           # Locked uv environment
└── README.md
```

## Main Files

### `max_vol_v2/quat`

This package contains the quaternion-native algorithms used in the paper:

- `maxvol_greedy`: two-sided Greedy MaxVol with QR or norm initialization;
- `rect_maxvol`: rectangular MaxVol row extension;
- `gmva`: alternating h-greedy MaxVol with quaternion volume checks;
- `adaptive_block_deim`: adaptive block DEIM using quaternion SVD and MaxVol;
- utility routines for quaternion pseudoinverse, complex embedding, and QR
  pivoting.

### `max_vol_v2/linear`

This package contains real-valued analogues used as implementation references
and sanity checks.

### `max_vol_v3`
This package containts QMCUR-based algorithms for comparison and cleaner code version of Greedy MaxVol algorithm

### `rgb_experiments.ipynb`

Main notebook for RGB image reconstruction. It evaluates:

- Greedy MaxVol variants with different inverse/update strategies;
- Tensor-CUR baseline;
- GMVA for several values of h;
- Adaptive Block DEIM for several block sizes;
- final high-resolution image comparison.

Numeric outputs are written to `results/`; figures are written to `figs/`.

### `rect_maxvol_applications.ipynb`

Notebook for the additional RectMaxVol applications:

- synthetic quaternion least-squares preconditioning;
- comparison with random rows, norm rows, square MaxVol, and RectMaxVol + QR;
- RectMaxVol row selection on CMU MoCap BVH trajectories;
- equal-size baselines: random rows, norm rows, KMeans centers, and leverage
  scores.

### `video_coreset_experiments.ipynb`

Notebook for video coreset selection experiment on Cute-Three-Kittens-Dancing video:

- Greedy MaxVol and RectMaxVol application for video coreset selection
- Comparison with QMCUR-based algorithms

Numeric outputs are written to `results/video_coreset_kittens_high_resolution/`; figures are written to `figs/video_coreset_kittens_high_resolution/`.

### `cur_pictures_forest.ipynb` and `cur_pictures_cat.ipynb`

Small focused notebooks for image-specific CUR reconstruction demonstrations.

## Data

The experiments use:

- [JPEG Happywhale 256x256 RGB images](https://www.kaggle.com/datasets/rdizzl3/jpeg-happywhale-256x256) for image reconstruction experiments;
- a high-resolution images stored in `high_resolution_imgs/`;
- [Cute-Three-Kittens-Dancing video](https://media.greenscreenmemes.com/2026/07/Cute-Three-Kittens-Dancing-Green-Screen.mp4) stored in `high_resolution_imgs/`;
- [CMU Motion Capture Database BVH files](https://github.com/una-dinosauria/cmu-mocap) for the MoCap experiments.

