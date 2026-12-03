# DWCM infrared–visible image fusion

Train the full dual-wavelet model on M3FD or MSRS and produce colour fused images. Each dataset has a separate pair of training configurations.

## Environment

Use Linux x86-64 with an NVIDIA GPU supported by the CUDA 11.7 PyTorch build (the original jobs targeted A40). The reference environment uses Python 3.8, PyTorch 1.13.0 and torchvision 0.14.0. Download the two Linux cp38 wheels linked under *Main Environment* in [MambaDFuse](https://github.com/Lizhe1228/MambaDFuse#2main-environment) into the working directory.

```bash
conda create -n dwcm python=3.8 -y
conda activate dwcm
python -m pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
python -m pip install ./causal_conv1d-1.0.0+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl ./mamba_ssm-1.0.1+cu118torch1.13cxx11abiFALSE-cp38-cp38-linux_x86_64.whl
python -c "import torch, causal_conv1d_cuda, selective_scan_cuda, network_WMamba; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

The local `mamba_simple.py` uses the bundled selective-scan Python interface from the training environment. The wheels provide the compiled kernels. Keep the local Python files in the repository. The Mamba components retain their upstream copyright notices. See [Mamba](https://github.com/state-spaces/mamba) and [its license](licenses/Mamba-Apache-2.0.txt).

## Data

Run commands from the repository root. Place the prepared datasets under `datasets/M3FD_split` and `datasets/MSRS`, or link those directories to existing splits. Each has this layout:

```text
train/ir/       infrared images
train/vi/       registered visible images
train/labels/   one text file per training pair
test/ir/        infrared images
test/vi/        registered visible images
```

Use matching filename stems and image dimensions across modalities. The training loss uses boxes in the format `class_id center_x center_y width height`, with coordinates normalized to [0,1]. The object branch uses IDs 0 and 1. Keep an empty text file for training images without boxes. Inference takes only paired images.

The M3FD experiment used 2400/600/1200 train/validation/test pairs. For MSRS, retain the original test split. Sort the original training stems, shuffle with Python `random.Random(3407)`, and reserve the first `round(0.1 * len(stems))` for validation. To reproduce the MSRS training labels, split each semantic mask into 8-connected components for IDs 2 (person) and 1 (car), keep components of at least 16 pixels, and encode their bounding boxes as classes 0 and 1 respectively.

## M3FD

```bash
python Train.py --opt configs/m3fd_pretrain.json
python Train.py --opt configs/m3fd_refine.json
python Test.py --data_root ./datasets/M3FD_split/test --dataset M3FD --model_path ./Model/M3FD_refine/models --model_number 14
```

Fused images are written to `results/M3FD_14/*.bmp`.

## MSRS

```bash
python Train.py --opt configs/msrs_pretrain.json
python Train.py --opt configs/msrs_refine.json
python Test.py --data_root ./datasets/MSRS/test --dataset MSRS --checkpoint ./Model/MSRS_refine/models/best.pt
```

Fused images are written to `results/MSRS_best/*.bmp`. Both datasets use seed 3407, 128×128 crops, batch size 4 and 30 pretraining epochs. Refinement loads `29_WMamba.pth`, trains the prediction heads for 5 epochs, then jointly fine-tunes for 10. The M3FD command uses the last refinement epoch (zero-based 14). The MSRS command follows the project's MSRS full-model inference job and uses the lowest joint-stage training-loss checkpoint. To resume an interrupted stage, rerun its training command with its model directory in place.
