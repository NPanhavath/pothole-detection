# 🕳️ Pothole Detection with YOLOv12s

A deep learning-based pothole detection system using YOLOv12s (YOLO) model with a Streamlit web interface for real-time detection on images and videos.

---

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [CUDA Setup (GPU Acceleration)](#cuda-setup-gpu-acceleration)
- [Running the Project](#running-the-project)
- [Usage](#usage)
- [Model Training](#model-training)
- [Troubleshooting](#troubleshooting)

---

## ✨ Features

- **Image Detection**: Upload images for pothole detection with bounding boxes
- **Video Detection**: Process videos frame-by-frame with real-time detection
- **GPU Acceleration**: CUDA support for faster inference
- **Interactive UI**: Streamlit-based web interface with adjustable parameters
- **Customizable Settings**: 
  - Confidence threshold
  - IoU threshold
  - FP16 precision
  - Device selection (CPU/GPU)
- **Pre-trained Model**: Uses `best.pt` trained on pothole dataset

---

## 📁 Project Structure

```
Project/
├── app.py                      # Streamlit web application
├── main.py                     # Entry point to run the app
├── best.pt                     # Trained YOLOv12s model weights
├── Pothole_Detection.ipynb     # Jupyter notebook for training
├── process.md                  # Detailed training process documentation
├── pyproject.toml              # Project dependencies
├── README.md                   # This file
├── .venv/                      # Virtual environment
└── Dataset/                    # Training dataset (if present)
```

---

## 🔧 Requirements

- **Python**: 3.10 or higher
- **Operating System**: Windows, Linux, or macOS
- **GPU (Optional)**: NVIDIA GPU with CUDA support for faster inference
- **RAM**: Minimum 4GB (8GB+ recommended for video processing)

### Dependencies

- `ultralytics>=8.4.8` - YOLO implementation
- `streamlit>=1.53.1` - Web interface
- `opencv-python>=4.13.0.90` - Video/image processing
- `numpy>=2.2.6` - Numerical computations
- `pillow>=12.1.0` - Image handling
- `torch` - PyTorch (automatically installed with ultralytics)

---

## 🚀 Installation

### Option 1: Using Python Virtual Environment (Recommended)

1. **Clone or navigate to the project directory**:
   ```bash
   cd "D:\ITC\Year 4\Semester I\Research Methedology\Project"
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**:
   - **Windows (PowerShell)**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Windows (CMD)**:
     ```cmd
     .venv\Scripts\activate.bat
     ```
   - **Linux/macOS**:
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   
   Or if using `pyproject.toml`:
   ```bash
   pip install -e .
   ```

### Option 2: Using UV Package Manager

If you have `uv` installed:

```bash
uv sync
```

---

## 🎮 CUDA Setup (GPU Acceleration)

To enable GPU acceleration for faster inference, you need to install CUDA and the appropriate PyTorch version.

### Step 1: Check NVIDIA GPU Compatibility

1. Verify you have an NVIDIA GPU:
   ```bash
   nvidia-smi
   ```

2. Check CUDA support:
   - Visit: https://developer.nvidia.com/cuda-gpus
   - Ensure your GPU has compute capability 3.5 or higher

### Step 2: Install NVIDIA Drivers

1. Download the latest NVIDIA drivers:
   - Visit: https://www.nvidia.com/Download/index.aspx
   - Select your GPU model and OS
   - Install the driver and restart your computer

2. Verify installation:
   ```bash
   nvidia-smi
   ```

### Step 3: Install CUDA Toolkit

1. **Download CUDA Toolkit** (CUDA 11.8 or 12.1 recommended):
   - Visit: https://developer.nvidia.com/cuda-downloads
   - Select your OS and architecture
   - Download and install

2. **For Windows**:
   - Run the installer (`.exe` file)
   - Choose "Express" installation
   - Add CUDA to PATH (usually done automatically)

3. **For Linux**:
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb
   sudo dpkg -i cuda-keyring_1.0-1_all.deb
   sudo apt-get update
   sudo apt-get -y install cuda
   ```

4. **Verify CUDA installation**:
   ```bash
   nvcc --version
   ```

### Step 4: Install PyTorch with CUDA Support

Uninstall CPU-only PyTorch (if installed):
```bash
pip uninstall torch torchvision torchaudio
```

Install PyTorch with CUDA support:

**For CUDA 11.8**:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1**:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For latest CUDA version**, visit: https://pytorch.org/get-started/locally/

### Step 5: Verify CUDA in PyTorch

Run Python and check:
```python
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version: {torch.version.cuda}")
print(f"GPU Device: {torch.cuda.get_device_name(0)}")
```

Expected output:
```
CUDA Available: True
CUDA Version: 11.8
GPU Device: NVIDIA GeForce RTX 3060
```

### Troubleshooting CUDA Installation

**Issue**: `torch.cuda.is_available()` returns `False`

**Solutions**:
1. Ensure NVIDIA drivers are up to date
2. Verify CUDA Toolkit is installed correctly
3. Check PyTorch was installed with CUDA support (not CPU-only version)
4. Restart your computer after installation
5. Reinstall PyTorch with the correct CUDA version

**Issue**: `CUDA out of memory` error

**Solutions**:
1. Reduce batch size in app settings
2. Enable FP16 (half precision) in the sidebar
3. Process videos with fewer frames
4. Close other GPU-intensive applications

---

## ▶️ Running the Project

### Method 1: Using main.py (Recommended)

```bash
python main.py
```

### Method 2: Direct Streamlit Command

```bash
streamlit run app.py
```

### Method 3: Using Python Module

```bash
python -m streamlit run app.py
```

After running, the application will open automatically in your default web browser at:
```
http://localhost:8501
```

---

## 📖 Usage

### Running Pothole Detection

1. **Start the application** using one of the methods above

2. **Check GPU Status** (in sidebar):
   - "CUDA available: True" means GPU is enabled
   - GPU name will be displayed if available

3. **Configure Settings** (in sidebar):
   - **Model path**: Path to `best.pt` (default: `best.pt`)
   - **Confidence**: Detection confidence threshold (0.25 default)
   - **IoU**: Intersection over Union threshold (0.45 default)
   - **Use FP16**: Enable for faster GPU inference
   - **Device**: Select `auto`, `cpu`, or `cuda:0`
   - **Max video frames**: Limit frames processed (0 = all frames)

4. **Upload Content**:
   - **For Images**: Upload `.jpg`, `.jpeg`, or `.png` files
   - **For Videos**: Upload `.mp4`, `.avi`, or `.mov` files

5. **View Results**:
   - Detection results will display with bounding boxes
   - For videos, processed video will be available for download

### Example Workflow

```bash
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run the application
python main.py

# 3. Open browser to http://localhost:8501

# 4. Upload an image or video

# 5. Adjust confidence threshold if needed

# 6. View detected potholes with bounding boxes
```

---

## 🎓 Model Training

To train your own model or retrain with new data, refer to:

1. **[process.md](process.md)** - Complete training process documentation
2. **[Pothole_Detection.ipynb](Pothole_Detection.ipynb)** - Jupyter notebook with training code

### Quick Training Overview

1. Prepare dataset in YOLO format
2. Create `dataset.yaml` configuration
3. Install Ultralytics: `pip install ultralytics`
4. Run training:
   ```bash
   yolo detect train data=dataset.yaml model=yolo12s.pt epochs=60 imgsz=640
   ```
5. Use `best.pt` from training results

---

## 🔍 Troubleshooting

### Common Issues

**1. ModuleNotFoundError: No module named 'streamlit'**
- **Solution**: Activate virtual environment and install dependencies:
  ```bash
  .\.venv\Scripts\Activate.ps1
  pip install -e .
  ```

**2. Model file not found (best.pt)**
- **Solution**: Ensure `best.pt` is in the project root directory
- Or specify the correct path in the sidebar

**3. CUDA not available**
- **Solution**: Follow [CUDA Setup](#cuda-setup-gpu-acceleration) section
- Check PyTorch installation: `pip show torch`

**4. Video processing is slow**
- **Solution**: 
  - Enable GPU acceleration
  - Use FP16 mode
  - Set max frames limit
  - Reduce video resolution

**5. Port 8501 already in use**
- **Solution**:
  ```bash
  streamlit run app.py --server.port 8502
  ```

**6. Permission denied on activation script**
- **Solution** (Windows PowerShell):
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  ```

### Performance Tips

- **For faster inference**: Use GPU with CUDA enabled
- **For lower memory usage**: Enable FP16 precision
- **For video processing**: Process fewer frames or lower resolution
- **For accuracy**: Adjust confidence threshold (lower = more detections)

---

## 📊 Model Information

- **Architecture**: YOLOv12s (Small)
- **Input Size**: 640×640
- **Classes**: 1 (Pothole)
- **Training**: 60 epochs with AdamW optimizer
- **Framework**: Ultralytics YOLO

---

## 📝 License

This project is for educational and research purposes.

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Submit a pull request

---

## 📧 Contact

For questions or issues, please create an issue in the repository.

---

**Last Updated**: January 28, 2026  
**Python Version**: 3.10+  
**YOLO Version**: v12s
