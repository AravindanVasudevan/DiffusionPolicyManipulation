# Manipulation

Diffusion policy for Franka pick-and-place in Isaac Lab.

## Setup

Install [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) first, then:

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Collect scripted demos -> Dataset/pick_place_demos.hdf5
python Scripts/collect_dataset.py --num_demos 50 --headless

# 2. Train -> checkpoints/
python Scripts/train.py

# 3. Evaluate in sim
python Scripts/evaluate.py --checkpoint checkpoints/latest.pt --command "red cube"
```
