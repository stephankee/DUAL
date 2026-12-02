# DUAL

Code and trained weights for DUAL: Directional-Contextual Attention with Uncertainty-Aware Ego-Motion Alignment Learning for Radar Imaging.

## Setup

```bash
pip install -r requirements.txt
```

Inference uses bfloat16 and requires a CUDA GPU.

## Data

DUAL is evaluated on ColoRadar, a dataset with synchronized millimeter-wave radar, 3D lidar, and IMU measurements.

- [Download the original ColoRadar dataset](https://arpg.colorado.edu/coloradar/#downloads) from the University of Colorado Boulder.
- [ColoRadar: The direct 3D millimeter wave radar dataset](https://doi.org/10.1177/02783649211068535), Andrew Kramer, Kyle Harlow, Christopher Williams, and Christoffer Heckman, *The International Journal of Robotics Research*, 2022.

Pass the preprocessed ColoRadar directory to `--dataset`. The official archives need to be converted to the following layout, with paired radar and lidar frames saved as `.npy` files:

```text
axes.npz
RadarData/
LidarRawData/
```

## Run

```bash
python eval_temporal.py --dataset /path/to/coloradar
```

The checkpoint is `weights/checkpoint.pth`. Results are written to `results/temporal.json`.

## Additional Materials

We are preparing additional materials and will publish them in this repository.
