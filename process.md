# Pothole Detection Training Process using YOLOv12s

## Overview
This document describes the complete process for training a YOLOv12s model for pothole detection. The process involves dataset preparation, model training, evaluation, and inference.

---

## 1. Dataset Preparation

### 1.1 Unzip Dataset
**Objective**: Extract the pothole detection dataset to make it accessible for training.

**Steps**:
- Unzip the `Pothole_Detection.v1-v1-pothole-baseline.yolov12.zip` file
- Extract to `/content/` directory
- Verify the dataset structure contains `train/`, `valid/`, and `test/` folders

**Code**:
```python
import zipfile
import os

zip_file_path = '/content/Pothole_Detection.v1-v1-pothole-baseline.yolov12.zip'
extract_dir = '/content/'

os.makedirs(extract_dir, exist_ok=True)

with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)
```

### 1.2 Create Dataset Configuration
**Objective**: Define the dataset structure and classes for YOLO training.

**Steps**:
- Create a `dataset.yaml` file in `/content/` directory
- Specify paths for training, validation, and test datasets
- Define the single class: 'Pothole'

**Dataset Structure**:
```yaml
path: /content/
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['Pothole']
```

**Code**:
```python
dataset_yaml_content = """
path: /content/
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['Pothole']
"""

dataset_yaml_path = '/content/dataset.yaml'

with open(dataset_yaml_path, 'w') as f:
    f.write(dataset_yaml_content)
```

---

## 2. Environment Setup

### 2.1 Install Required Packages
**Objective**: Install the Ultralytics library for YOLO model training and inference.

**Command**:
```bash
pip install ultralytics
```

**Package**: `ultralytics` - Provides the YOLO command-line interface and Python API

---

## 3. Model Training

### 3.1 Training Configuration
**Model**: YOLOv12s (Small variant)
**Pre-trained Weights**: `yolo12s.pt`

**Training Hyperparameters**:
- **Image Size**: 640x640
- **Epochs**: 60
- **Batch Size**: 16
- **Patience**: 15 (early stopping)
- **Optimizer**: AdamW
- **Learning Rate**: 0.001
- **Workers**: 4
- **Close Mosaic**: 10
- **Cache**: True (cache images in memory for faster training)
- **Device**: 0 (GPU)
- **AMP**: True (Automatic Mixed Precision)
- **Experiment Name**: yolo12s_fast

### 3.2 Training Command
```bash
yolo detect train \
  data=/content/dataset.yaml \
  model=yolo12s.pt \
  imgsz=640 \
  epochs=60 \
  batch=16 \
  patience=15 \
  optimizer=AdamW \
  lr0=0.001 \
  workers=4 \
  close_mosaic=10 \
  cache=True \
  device=0 \
  amp=True \
  name=yolo12s_fast
```

### 3.3 Training Outputs
**Model Checkpoint**: `/content/runs/detect/yolo12s_fast/weights/best.pt`
**Training Logs**: `/content/runs/detect/yolo12s_fast/`

---

## 4. Model Evaluation

### 4.1 Test Set Evaluation
**Objective**: Evaluate the trained model on unseen test data to get unbiased performance metrics.

**Code**:
```python
from ultralytics import YOLO

model_path = '/content/runs/detect/yolo12s_fast/weights/best.pt'
model = YOLO(model_path)

metrics = model.val(data='/content/dataset.yaml', split='test')

print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"Precision: {metrics.box.p.item():.4f}")
print(f"Recall: {metrics.box.r.item():.4f}")
```

### 4.2 Evaluation Metrics
- **mAP50-95**: Mean Average Precision across IoU thresholds 0.5 to 0.95
- **mAP50**: Mean Average Precision at IoU threshold 0.5
- **Precision**: Ratio of true positive detections to all positive detections
- **Recall**: Ratio of true positive detections to all ground truth objects

---

## 5. Inference

### 5.1 Single Image Detection
**Objective**: Run pothole detection on a single input image.

**Steps**:
1. Prepare or upload an input image
2. Load the trained model (`best.pt`)
3. Perform inference with confidence threshold
4. Visualize results with bounding boxes

**Code**:
```python
from ultralytics import YOLO
from IPython.display import Image
import glob
import os

# Load trained model
model_path = '/content/runs/detect/yolo12s_fast/weights/best.pt'
model = YOLO(model_path)

# Perform inference
input_image_path = '/content/pothole.jpg'
results = model.predict(source=input_image_path, save=True, conf=0.5)

# Find and display result image
runs_dir = '/content/runs/detect'
latest_predict_run = sorted(glob.glob(os.path.join(runs_dir, 'predict*')))[-1]
result_image_path = os.path.join(latest_predict_run, os.path.basename(input_image_path))

display(Image(filename=result_image_path))
```

### 5.2 Download Trained Model
**Objective**: Download the best model weights for deployment.

**Code**:
```python
from google.colab import files
files.download('/content/runs/detect/yolo12s_fast/weights/best.pt')
```

### 5.3 Webcam Inference (Optional)
**Objective**: Capture images from webcam and perform real-time pothole detection.

**Note**: Requires JavaScript integration in Colab environment to access camera feed.

---

## 6. Model Deployment Considerations

### 6.1 Model Export Options
- **PyTorch**: `.pt` format (default)
- **ONNX**: For cross-platform deployment
- **TensorFlow**: TF SavedModel or TFLite
- **CoreML**: For iOS deployment
- **TensorRT**: For NVIDIA GPU optimization

### 6.2 Export Command Example
```bash
yolo export model=best.pt format=onnx
```

---

## 7. Key Features of This Implementation

1. **YOLOv12s Architecture**: Small variant balancing speed and accuracy
2. **AdamW Optimizer**: Advanced optimizer for better convergence
3. **Early Stopping**: Patience=15 to prevent overfitting
4. **Mixed Precision Training**: AMP for faster training on modern GPUs
5. **Data Augmentation**: Mosaic augmentation with close_mosaic=10
6. **Image Caching**: Cache=True for faster data loading

---

## 8. Training Tips

1. **Monitor Training**: Check loss curves and mAP during training
2. **Adjust Batch Size**: Based on GPU memory availability
3. **Learning Rate**: Fine-tune if convergence is slow or unstable
4. **Data Augmentation**: Adjust based on dataset size and variability
5. **Class Balance**: Ensure sufficient pothole examples in training data

---

## 9. Troubleshooting

### Common Issues:
- **Out of Memory**: Reduce batch size or image size
- **Poor Detection**: Increase epochs or adjust confidence threshold
- **Overfitting**: Increase patience or add more training data
- **Slow Training**: Enable cache, use GPU, or reduce workers

---

## References

- **Ultralytics YOLOv12**: https://github.com/ultralytics/ultralytics
- **YOLO Documentation**: https://docs.ultralytics.com/
- **Dataset Format**: YOLO format with images and labels directories

---

**Date Created**: January 28, 2026
**Model Version**: YOLOv12s
**Task**: Object Detection - Pothole Detection
