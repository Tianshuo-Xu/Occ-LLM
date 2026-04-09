# Occ-LLM: Enhancing Autonomous Driving with Occupancy-Based Large Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2502.06419-b31b1b.svg)](https://arxiv.org/abs/2502.06419)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

Large Language Models (LLMs) have recently advanced robotic and autonomous driving research. In this work, we present the first occupancy-based large language model, Occ-LLM, which integrates LLM reasoning with occupancy representation. To encode occupancy for LLM input and alleviate occupancy category imbalance, we propose Motion Separation VAE (MS-VAE), which separates dynamic objects from static scenes before VAE encoding. This design helps the model focus on dynamic trajectories while maintaining high-fidelity reconstruction of static context. Occ-LLM is validated on 4D occupancy forecasting, self-ego planning, and occupancy-based scene question answering, and achieves strong improvements over prior methods, including about 6% IoU and 4% mIoU gains on 4D occupancy forecasting.

## TODO

- [x] MS-VAE (Training, validation, and visualization)
- [ ] Occ-LLM

## MS-VAE

Our MS-VAE is optimized from the OccWorld VAE line and improves reconstruction quality substantially with much fewer parameters.


| Methods | Latent Shape | Parameters(M) | Reconstruction IoU ↑ | mIoU ↑ |
|--------|--------------|---------------|----------------------|--------|
| OccWorld | 50,50,128 | 14.28 | 59.07 | 60.50 |
| Baseline | 50,50,32 | 2.25 | 57.90 | 59.34 |
| +3D Conv. | 50,50,32 | 2.30 | 61.94 | 65.81 |
| +Motion Separation | 50,50,64 | 2.30 | 62.74 | 71.08 |

## Data

1. Download [nuScenes](https://www.nuscenes.org/).
2. Organize data as:

```text
data/
├── nuscenes/
│   ├── samples/
│   ├── sweeps/
│   ├── maps/
│   └── v1.0-trainval/
├── nuscenes_infos_train_temporal_v3_scene.pkl
└── nuscenes_infos_val_temporal_v3_scene.pkl
```

3. Set paths in config files (for example in config/train_vqvae.py).

## Training

```bash
python train.py --py-config config/train_vqvae.py --work-dir ./outputs/msvae_train
```

Optional small setting:

```bash
python train.py --py-config config/train_vqvae_small.py --work-dir ./outputs/msvae_small
```

## Inference

```bash
python train.py --py-config config/visualize_vqvae.py --work-dir ./outputs/msvae_infer
```

## Acknowledgement

We thank prior open-source efforts, especially [OccWorld](https://github.com/wzzheng/OccWorld), for foundational support to MS-VAE research.

Citation link:
```
@inproceedings{xu2025occ,
  title={Occ-LLM: Enhancing autonomous driving with occupancy-based large language models},
  author={Xu, Tianshuo and Lu, Hao and Yan, Xu and Cai, Yingjie and Liu, Bingbing and Chen, Yingcong},
  booktitle={2025 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={8434--8441},
  year={2025},
  organization={IEEE}
}
```# Occ-LLM
