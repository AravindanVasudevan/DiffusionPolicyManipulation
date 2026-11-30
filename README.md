# Manipulation

Language-conditioned pick-and-place for a Franka Panda in Isaac Lab. A [SmolVLA](https://huggingface.co/lerobot/smolvla_base)
policy (LeRobot) is fine-tuned on scripted demos. It sees one head camera and the robot state, and gets the task as text,
e.g. *"pick up the red cube and place it in the target bin"*. It picks one of 9 objects (cube / block / cylinder, each in red / green / blue).

## Setup

Install [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) first, then, in the same environment:

```bash
pip install -r requirements.txt

# LeRobot's runtime deps, with numpy/torch/transformers pinned to Isaac Sim's versions
pip install "datasets>=4,<5" "pyarrow==21.0.0" "deepdiff>=7.0.1,<9" "accelerate>=1.10,<2" \
    "diffusers>=0.27.2,<0.36" "av>=15,<16" "pyserial>=3.5,<4" "num2words>=0.5.14,<0.6" \
    -c <(printf "numpy==1.26.0\ntorch==2.7.0+cu128\ntorchvision==0.22.0+cu128\ntransformers==4.57.6\nhuggingface-hub==0.36.2\n")

# LeRobot itself, without dependency resolution
pip install --no-deps lerobot==0.4.4 draccus==0.10.0 mergedeep "pyyaml-include==1.4.1" typing-inspect mypy_extensions
```

## Usage

```bash
# 1. Collect scripted demos -> Dataset/pick_place_demos.hdf5
#    (the recorder appends to an existing file; delete it to start fresh)
python Scripts/collect_dataset.py --num_envs 8 --num_demos 500 --headless

# 2. Fine-tune SmolVLA -> checkpoints/step_XXXXXX/ and checkpoints/latest/
python Scripts/train.py --batch_size 64 --max_iterations 20000
python Scripts/train.py --resume            # continue from checkpoints/latest/

# 3. Evaluate in sim (random object per episode, or fix one with --command)
python Scripts/evaluate.py --checkpoint checkpoints/latest --num_envs 4 --headless
python Scripts/evaluate.py --checkpoint checkpoints/latest --command "red cube"
```