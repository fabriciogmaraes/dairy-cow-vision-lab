# Dairy Cow Vision Lab

Hands-on computer vision lab with dairy cattle imagery: lightweight
CNNs, YOLO detection and udder segmentation, as groundwork for
mastitis detection research.

## Setup
```bash
python -m venv .venv
# Install PyTorch with CUDA first (adjust to your GPU/driver):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Roadmap
- [ ] Neural network fundamentals
- [ ] Cow identification with lightweight CNNs (OpenCows2020)
- [ ] Cattle detection with YOLO (OpenCows2020)
- [ ] Thermal udder segmentation (buffalo IR dataset)
- [ ] Gradio demo on Hugging Face Spaces