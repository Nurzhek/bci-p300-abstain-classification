#!/bin/bash
set -e

echo "==============================================="
echo "    SSVEP-BCI Classification Project Setup     "
echo "==============================================="

# 1. OS specific setups
if [ "$(uname)" == "Darwin" ]; then
    echo "[macOS Detected] Checking for libomp (required by XGBoost on Mac)..."
    if ! command -v brew &> /dev/null; then
        echo "Error: Homebrew is required on macOS to install XGBoost dependencies."
        echo "Please install Homebrew via https://brew.sh/ and re-run this script."
        exit 1
    fi
    if ! brew ls --versions libomp > /dev/null; then
        echo "=> Installing libomp..."
        brew install libomp
    else
        echo "=> libomp already installed."
    fi
elif [ "$(uname)" == "Linux" ]; then
    echo "[Linux Detected] Ensure 'libgomp1' is installed (e.g. 'sudo apt-get install libgomp1')."
fi

# 2. Virtual environment
echo "==============================================="
echo "[Python] Creating virtual environment '.venv'..."
python3 -m venv .venv
source .venv/bin/activate

# 3. Dependencies
echo "[Python] Upgrading pip..."
pip install --upgrade pip
echo "[Python] Installing dependencies from requirements.txt..."
pip install -r requirements.txt

# 4. Jupyter kernel
echo "==============================================="
echo "[Jupyter] Registering custom kernel..."
python -m ipykernel install --user --name=bci_project_venv --display-name="Python (bci_project_venv)"

echo "==============================================="
echo "                 SETUP COMPLETE                 "
echo "==============================================="
echo "Next steps:"
echo "  1. source .venv/bin/activate"
echo "  2. make data    # download dataset (~3.6 GB)"
echo "  3. make train   # fit + calibrate models"
echo "  4. make eval    # generate metrics + plots"
echo "  5. make test    # run unit tests"
echo "==============================================="
