# Manipulation

Language-conditioned pick-and-place for a Franka Panda in Isaac Lab. A [SmolVLA](https://huggingface.co/lerobot/smolvla_base)
policy (LeRobot) is fine-tuned on scripted demos. It sees one head camera and the robot state, and gets the task as text,
e.g. *"pick up the red cube and place it in the target bin"*. It picks one of 9 objects (cube / block / cylinder, each in red / green / blue).

## Setup

Tested with Isaac Sim 5.1.0 + Isaac Lab v2.3.2 on Python 3.11. Don't use Isaac Lab `main` (3.x): it needs
Python 3.12, a 595+ driver and transformers 5, which LeRobot 0.4.4 doesn't support.

### Isaac Sim + Isaac Lab

```bash
conda create -y -n isaac python=3.11
conda activate isaac                     # isaaclab.sh installs into the activated env
export OMNI_KIT_ACCEPT_EULA=YES
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
echo "setuptools<81" > /tmp/build_constraints.txt
pip install --build-constraint /tmp/build_constraints.txt flatdict==4.0.1
./isaaclab.sh --install
pip install "tensordict<0.15"
cd ..

# Check
python -c "import isaacsim, isaaclab, torch; print(torch.__version__, torch.cuda.is_available())"
```

### This repo

In the same environment:

```bash
pip install -r requirements.txt

# 1) Lock the torch / torchvision / numpy that Isaac Lab installed, so pip can't change them
python -c "import torch, torchvision, numpy as np; v = lambda m: m.__version__.split('+')[0]; \
print(f'torch=={v(torch)}\ntorchvision=={v(torchvision)}\nnumpy=={np.__version__}')" > /tmp/isaac_pins.txt

# 2) LeRobot's runtime deps (transformers 4.x and huggingface-hub < 0.36 are what LeRobot 0.4.4 needs)
pip install -c /tmp/isaac_pins.txt \
    "transformers>=4.57.1,<5" "huggingface-hub>=0.34.2,<0.36" "safetensors>=0.4.3,<1" \
    "datasets>=4,<5" "pyarrow==21.0.0" "deepdiff>=7.0.1,<9" "accelerate>=1.10,<2" \
    "diffusers>=0.27.2,<0.36" "av>=15,<16" "pyserial>=3.5,<4" "num2words>=0.5.14,<0.6" \
    "imageio[ffmpeg]>=2.34,<3" "einops>=0.8,<0.9" "termcolor>=2.4,<4" "jsonlines>=4,<5" \
    "gymnasium>=1.1.1,<2" "opencv-python-headless>=4.9,<4.13"

# 3) LeRobot itself, without dependency resolution (its own pins would replace Isaac's torch/numpy)
pip install --no-deps lerobot==0.4.4 draccus==0.10.0 mergedeep "pyyaml-include==1.4.1" typing-inspect mypy_extensions toml

# 4) Check
python -c "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; import torch, numpy, transformers; \
print('OK', torch.__version__, numpy.__version__, transformers.__version__)"
```

## Usage

```bash
# 1. Collect scripted demos -> Dataset/pick_place_demos.hdf5 (overwrites an existing file)
#    The first run on a fresh install spends a few minutes compiling shaders.
python Scripts/collect_dataset.py --num_envs 8 --num_demos 2000 --headless

# 2. Fine-tune SmolVLA -> checkpoints/best/ (lowest val loss) and checkpoints/latest/
python Scripts/train.py --batch_size 64 --max_iterations 20000
python Scripts/train.py --resume            # continue from checkpoints/latest/

# 3. Evaluate in sim (random object per episode, or fix one with --command)
python Scripts/evaluate.py --checkpoint checkpoints/latest --num_envs 4 --headless
python Scripts/evaluate.py --checkpoint checkpoints/latest --command "red cube"
```