#!/bin/bash
# ============================================================
# VITA-LeWM Environment Setup Script
# Tested on: Ubuntu 22.04, Python 3.10, CUDA 12.1
# GPU: NVIDIA RTX 3080 Ti / A100 / etc.
# ============================================================

set -e

echo "============================================"
echo "  VITA-LeWM Environment Setup"
echo "============================================"

# --- 0. Check prerequisites ---
echo ""
echo "[0/6] Checking prerequisites..."

if ! command -v git &> /dev/null; then
    echo "ERROR: git not found. Install with: sudo apt install git"
    exit 1
fi

if ! nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found. Please install NVIDIA drivers."
    exit 1
fi

python3_version=$(python3 --version 2>&1 | grep -oP '3\.\d+')
echo "  Python: $(python3 --version)"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "  CUDA driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"

# --- 1. Install uv (fast Python package manager) ---
echo ""
echo "[1/6] Installing uv..."
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
else
    echo "  uv already installed: $(uv --version)"
fi

# --- 2. Install system dependencies ---
echo ""
echo "[2/6] Installing system dependencies..."
sudo apt update -qq
sudo apt install -y -qq ffmpeg build-essential cmake

# Check CUDA toolkit
if ! command -v nvcc &> /dev/null; then
    echo ""
    echo "  CUDA toolkit not found. Installing cuda-toolkit-12-1..."
    echo "  (This may take a few minutes)"
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    sudo apt update -qq
    sudo apt install -y -qq cuda-toolkit-12-1
    rm -f cuda-keyring_1.1-1_all.deb
    export CUDA_HOME=/usr/local/cuda-12.1
    echo 'export CUDA_HOME=/usr/local/cuda-12.1' >> ~/.bashrc
    echo 'export PATH=$CUDA_HOME/bin:$PATH' >> ~/.bashrc
    echo 'export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
else
    echo "  CUDA toolkit found: $(nvcc --version | grep release | awk '{print $6}')"
fi

# --- 3. Clone repositories ---
echo ""
echo "[3/6] Cloning repositories..."
WORKSPACE=${WORKSPACE:-$(pwd)}
cd "$WORKSPACE"

if [ ! -d "RoboTwin" ]; then
    echo "  Cloning RoboTwin..."
    git clone https://github.com/TianxingChen/RoboTwin.git  # replace with your fork if needed
fi

if [ ! -d "VITA" ]; then
    echo "  Cloning VITA..."
    git clone https://github.com/ucd-dare/VITA.git
fi

if [ ! -d "le-wm" ]; then
    echo "  Cloning LeWM..."
    git clone https://github.com/lucas-maes/le-wm.git
fi

# --- 4. Create virtual environment and install Python packages ---
echo ""
echo "[4/6] Setting up Python environment..."
cd "$WORKSPACE/RoboTwin/policy/VITA"

# Create venv
if [ ! -d ".venv" ]; then
    uv venv --python=3.10 .venv
fi

PYTHON="$WORKSPACE/RoboTwin/policy/VITA/.venv/bin/python"
UV_PIP="uv pip install --python $PYTHON"

# PyTorch (CUDA 12.1)
echo "  Installing PyTorch (CUDA 12.1)..."
$UV_PIP torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# VITA dependencies
echo "  Installing VITA dependencies..."
$UV_PIP \
    "transformers>=5.0" \
    "diffusers==0.31.0" \
    "einops>=0.8.0" \
    "timm>=1.0.0" \
    "torchcfm>=1.0.5" \
    "omegaconf==2.3.0" \
    "hydra-core==1.3.2" \
    "h5py>=3.10.0" \
    "opencv-python-headless>=4.8.0" \
    "numpy==1.26.4" \
    "pyyaml>=6.0" \
    "wandb" \
    "tqdm" \
    "setuptools<81"

# Install VITA as editable package
echo "  Installing VITA (flare) package..."
$UV_PIP -e "$WORKSPACE/VITA"

# Install RoboTwin (with SAPIEN etc.)
echo "  Installing RoboTwin..."
cd "$WORKSPACE/RoboTwin"
$UV_PIP -e . --no-build-isolation

# --- 5. Download RoboTwin assets ---
echo ""
echo "[5/6] Downloading RoboTwin assets..."
cd "$WORKSPACE/RoboTwin/assets"
if [ ! -d "objects" ]; then
    $PYTHON _download.py
    for f in *.zip; do
        [ -f "$f" ] && unzip -qo "$f" && echo "  Extracted $f"
    done
else
    echo "  Assets already downloaded."
fi

# --- 6. Verify installation ---
echo ""
echo "[6/6] Verifying installation..."
cd "$WORKSPACE/RoboTwin/policy/VITA"

$PYTHON -c "
import torch
print(f'  torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')
from flare.policies.vita.vita_policy import VitaPolicy
print(f'  VITA VitaPolicy: OK')
from vita_lewm_policy import VitaLeWMPolicy
print(f'  VITA-LeWM VitaLeWMPolicy: OK')
from robotwin_dataset import RoboTwinDataset
print(f'  RoboTwinDataset: OK')
from lewm_modules import SIGReg, ARPredictor
print(f'  LeWM modules (SIGReg, ARPredictor): OK')
print()
print('  All checks passed!')
"

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Usage:"
echo "  cd $WORKSPACE/RoboTwin"
echo "  source policy/VITA/.venv/bin/activate"
echo ""
echo "  # Collect data"
echo "  bash collect_data.sh place_bread_basket demo_clean 0"
echo ""
echo "  # Train (VITA baseline)"
echo "  cd policy/VITA"
echo "  bash train.sh place_bread_basket demo_clean 50"
echo ""
echo "  # Train (VITA + LeWM: SIGReg + ViT + ARPredictor)"
echo "  bash train.sh place_bread_basket demo_clean 50 \\"
echo "      --use_sigreg --use_lewm_vit --use_ar_predictor"
echo ""
echo "  # Evaluate"
echo "  cd $WORKSPACE/RoboTwin"
echo "  bash policy/VITA/eval.sh place_bread_basket demo_clean best 0 0"
echo ""
