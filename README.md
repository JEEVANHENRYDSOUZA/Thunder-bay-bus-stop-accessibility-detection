# Computer Vision-Based Bus Stop Accessibility Analysis Using YOLOv8

> Research project | Lakehead University | COMP-5422: Computer Vision and Image Analysis | December 2026  
> Research focus: Object detection, accessibility assessment, and deep learning applied to public transportation infrastructure.

## Overview

This project investigates the application of computer vision and deep learning to assess public transportation infrastructure, with a particular focus on bus-stop accessibility in Thunder Bay, Ontario, Canada.

The project develops an object detection pipeline using a custom-collected dataset of bus-stop images and a pretrained YOLOv8 model fine-tuned through transfer learning.

The dataset was collected across 729 unique bus-stop locations, with approximately 3,000 images gathered for analysis. A subset of approximately 1,198 images was prepared for the annotated model-development workflow using CVAT.

The objective is to investigate whether computer vision can automatically identify accessibility-related infrastructure and environmental features, including shelters, seating, payment facilities, shade, and potential accessibility barriers.

The project combines dataset collection, image preprocessing, annotation, deep learning, and model evaluation into a reproducible object detection workflow.

## Research problem

Public transportation accessibility depends on several physical and environmental characteristics of bus stops.

Traditional accessibility assessments often require manual inspection of individual locations. This can be time-consuming when evaluating a large number of bus stops.

Computer vision provides an opportunity to automate the identification of infrastructure and environmental features from images.

However, several challenges arise:

1. Environmental variability: Bus stops differ in design, surrounding infrastructure, and physical conditions.
2. Lighting conditions: Changes in illumination can affect object detection performance.
3. Dataset limitations: Publicly available images may not adequately represent local infrastructure.
4. Annotation quality: Accurate object detection depends on consistent and reliable annotations.
5. Accessibility interpretation: Identifying infrastructure does not automatically establish whether a bus stop meets accessibility requirements.

This project investigates these challenges through a custom dataset and a YOLO-based object detection pipeline.

## Research objectives

- Develop a custom image dataset representing bus stops in Thunder Bay.
- Annotate accessibility-related objects and environmental features using CVAT.
- Perform image analysis and preprocessing.
- Investigate image augmentation techniques.
- Fine-tune a pretrained YOLOv8 object detection model.
- Evaluate detection performance using standard object detection metrics.
- Identify limitations associated with dataset size, lighting, and class distribution.
- Explore the feasibility of automated bus-stop accessibility analysis.

## System architecture

The project follows a data-driven computer vision pipeline, beginning with image collection and ending with model inference and evaluation.

### System flow diagram

The following diagram illustrates the overall research methodology.

```mermaid
flowchart TD
    A["Bus Stop Data Collection<br/>Thunder Bay, Ontario"] 
    --> B["Image Dataset<br/>729 Unique Bus Stops"]

    B --> C["Image Preprocessing"]
    C --> D["Image Analysis<br/>Brightness, Contrast, Sharpness"]

    D --> E["Image Annotation<br/>CVAT"]
    E --> F["Annotated Dataset<br/>Bounding Box Labels"]

    F --> G["YOLO Dataset Preparation"]
    G --> H["Train / Validation / Test Split"]

    H --> I["Pretrained YOLOv8n"]
    I --> J["Transfer Learning<br/>Custom Dataset"]

    J --> K["Trained Detection Model"]

    K --> L["Model Validation"]
    L --> M["Precision / Recall / mAP"]

    K --> N["Inference on Unseen Images"]
    N --> O["Object Detection Results"]

    M --> P["Performance Analysis"]
    O --> P
```

## Dataset collection

The dataset was collected from public bus-stop locations in Thunder Bay, Ontario.

### Dataset summary

| Attribute | Description |
|---|---|
| Geographic area | Thunder Bay, Ontario, Canada |
| Unique bus stops | 729 |
| Images collected | Approximately 3,000 |
| Images in annotated workflow | Approximately 1,198 |
| Annotation tool | CVAT |
| Annotation type | Bounding boxes |
| Dataset format | YOLO |
| Application | Object detection and accessibility analysis |

The dataset was designed to capture different physical characteristics of bus stops and their surrounding environments.

### Accessibility-related features

The research investigates visual features such as:

| Feature | Research relevance |
|---|---|
| Shelter | Availability of weather protection |
| Seating | Availability of passenger seating |
| Shade | Environmental protection |
| Payment facilities | Availability of payment infrastructure |
| Accessibility objects | Identification of accessibility-related infrastructure |
| Potential obstructions | Identification of possible physical barriers |

The final detection classes are defined by the annotations and the class ordering in the dataset configuration file.

### Lighting conditions

Lighting is an important consideration in outdoor computer vision applications.

The dataset analysis investigates image brightness and other image characteristics to understand how visual conditions may influence detection performance.

A particular dataset limitation is the availability of genuine nighttime bus-stop images.

Future dataset expansion will focus on collecting nighttime images and incorporating seasonal variations, particularly winter conditions.

## Image preprocessing and dataset analysis

Before model training, image characteristics were investigated to understand the quality and distribution of the collected data.

The analysis includes:

- Image dimensions.
- Brightness.
- Contrast.
- Sharpness.
- Saturation.
- Dark-pixel percentage.

These characteristics provide information about image quality and environmental variability.

### Image augmentation

Image augmentation can improve the diversity of the training dataset.

Potential augmentation techniques include:

- Brightness adjustments.
- Contrast adjustments.
- Image transformations.
- Other suitable visual augmentations.

Augmentation should be applied to the training dataset while maintaining the consistency of the corresponding bounding-box annotations.

## Annotation methodology

CVAT (Computer Vision Annotation Tool) was used to annotate the collected images.

Bounding boxes were created around the relevant objects to generate ground-truth annotations.

The annotation workflow consists of:

1. Importing images into CVAT.
2. Defining the object classes.
3. Drawing bounding boxes around relevant objects.
4. Reviewing annotation consistency.
5. Exporting annotations in the required format.
6. Converting the annotations into YOLO-compatible labels.

### YOLO annotation format

YOLO represents each bounding box using normalized coordinates.

Each annotation follows this structure:

```text
class_id x_center y_center width height
```

The coordinates are normalized relative to the image dimensions.

## Dataset preparation

Following annotation, the dataset was organized into the directory structure expected by YOLO.

```text
dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

The dataset configuration is defined in `data.yaml`.

Example configuration:

```yaml
path: ./dataset

train: images/train
val: images/val
test: images/test

nc: 5

names:
  0: class_0
  1: class_1
  2: class_2
  3: class_3
  4: class_4
```

Replace the example class names and class count with the exact labels exported from CVAT.

The training, validation, and testing subsets must be separated appropriately. Images from the same bus-stop location should ideally remain within the same subset to reduce data leakage between locations.

## Model architecture

### YOLOv8

This project uses YOLOv8, a single-stage object detection architecture developed by Ultralytics.

Object detection involves two primary tasks:

1. Object classification: Identifying the category of an object.
2. Bounding-box regression: Predicting the location and dimensions of the detected object.

### Transfer learning

Rather than training an object detection model entirely from scratch, the project uses pretrained YOLOv8n weights.

Transfer learning allows the model to reuse previously learned visual representations and adapt them to the custom bus-stop dataset.

The training process involves:

1. Loading pretrained YOLOv8n weights.
2. Configuring the custom dataset.
3. Fine-tuning the model.
4. Evaluating performance on validation data.
5. Saving the trained model weights.
6. Running inference on previously unseen images.

### Training environment

| Component | Configuration |
|---|---|
| Architecture | YOLOv8n |
| Framework | PyTorch |
| Implementation | Ultralytics |
| Pretrained weights | YOLOv8n |
| Hardware | Apple Silicon M3 |
| Acceleration | Apple MPS |
| Image size | 640 × 640 |

Training hyperparameters should be taken from the final experiment configuration when reporting reproducibility.

## Evaluation methodology

The model is evaluated using standard object detection metrics.

| Metric | Description |
|---|---|
| Precision | Measures the proportion of correct positive detections |
| Recall | Measures the proportion of actual objects detected |
| mAP@50 | Mean Average Precision at an IoU threshold of 0.50 |
| mAP@50-95 | Mean Average Precision across IoU thresholds from 0.50 to 0.95 |
| Confusion Matrix | Examines classification errors between object classes |

### Interpretation

Precision and recall provide complementary information about detection performance.

A model with high precision but low recall may miss several objects, while a model with high recall but low precision may generate many false detections.

mAP provides an aggregate measure of object detection performance across classes.

Actual experimental metrics should be reported from the final validation run rather than estimated from training results.

## Installation and dependencies

### Requirements

- Python 3.9 or newer.
- pip package manager.
- Virtual environment support.
- PyTorch.
- Ultralytics YOLO.
- OpenCV.
- NumPy.
- Pandas.
- Matplotlib.
- Sufficient storage for the dataset and model checkpoints.

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git

cd YOUR_REPOSITORY
```

### Create a virtual environment

```bash
python3 -m venv venv
```

Activate the environment on macOS/Linux:

```bash
source venv/bin/activate
```

For Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip

pip install ultralytics torch torchvision

pip install opencv-python numpy pandas matplotlib jupyter pyyaml
```

### Verify installation

```bash
python -c "import torch; print(torch.__version__)"
```

Verify Ultralytics:

```bash
yolo version
```

Check Apple MPS availability:

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

## How to run

### 1. Prepare the dataset

Download or obtain the annotated dataset and organize it according to the YOLO directory structure.

Ensure that `data.yaml` contains the correct dataset paths and class definitions.

### 2. Start Jupyter Notebook

```bash
jupyter notebook
```

Open the relevant dataset analysis or training notebook.

Execute the notebook cells in order to reproduce the corresponding preprocessing and analysis workflow.

### 3. Train the YOLOv8 model

Run the following command from the repository root:

```bash
yolo detect train \
    model=yolov8n.pt \
    data=dataset/data.yaml \
    epochs=100 \
    imgsz=640 \
    batch=4 \
    workers=0 \
    device=mps
```

The command uses the Apple Metal Performance Shaders backend where supported.

For CPU execution, replace `device=mps` with `device=cpu`.

Adjust the training parameters to match the experiment being reproduced.

### 4. Model checkpoints

Following training, the model checkpoints are stored in:

```text
runs/detect/train/weights/
```

Important files:

- `best.pt`: Best checkpoint selected during training.
- `last.pt`: Final training checkpoint.

### 5. Run inference

To perform object detection on new images:

```bash
yolo detect predict \
    model=runs/detect/train/weights/best.pt \
    source=new_images/ \
    conf=0.25 \
    save=True
```

The resulting images contain the predicted bounding boxes, object labels, and confidence scores.

### 6. Evaluate the model

Run validation using:

```bash
yolo detect val \
    model=runs/detect/train/weights/best.pt \
    data=dataset/data.yaml \
    imgsz=640 \
    device=mps
```

Review the generated evaluation metrics and confusion matrix.

## Research limitations

Several limitations must be considered when interpreting the results.

1. Geographic generalization: The dataset focuses on bus stops in Thunder Bay and may not represent other municipalities.
2. Dataset size: The number of annotated examples may limit the model's ability to generalize.
3. Lighting variability: Genuine nighttime images remain an important dataset gap.
4. Class imbalance: Unequal representation of object categories can affect detection performance.
5. Annotation quality: Inconsistent or incomplete bounding boxes may influence model evaluation.
6. Accessibility interpretation: Detecting shelters, seating, or obstructions does not independently establish whether a location satisfies accessibility standards.

## Future research directions

Potential improvements include:

- Expanding the dataset with genuine nighttime images.
- Collecting additional images across different seasons.
- Increasing representation of underrepresented object classes.
- Investigating the effect of image augmentation on model performance.
- Comparing different YOLO model variants.
- Exploring traditional machine learning approaches alongside deep learning.
- Integrating detection results with geographic information systems (GIS).
- Developing a more comprehensive accessibility scoring framework.

## Conclusion

This project investigates the feasibility of using computer vision to identify accessibility-related features in public transportation infrastructure.

By combining a custom-collected dataset, CVAT-based annotation, image preprocessing, and YOLOv8 transfer learning, the research establishes an object detection workflow for bus-stop image analysis.

The project also highlights the challenges of developing computer vision systems for real-world environments, particularly with respect to dataset diversity, lighting conditions, annotation quality, and model generalization.

The resulting work provides a foundation for further research into automated public transportation infrastructure assessment.

## Reproducibility

For reproducible experimentation, the following should be maintained:

- Original dataset and annotation records.
- Dataset split configuration.
- Class definitions.
- Preprocessing and augmentation parameters.
- Model architecture and pretrained weights.
- Training hyperparameters.
- Validation metrics.
- Model checkpoints.

Large datasets and trained model weights may be hosted separately from the GitHub source repository.

## Repository structure

```text
Bus-Stop-Accessibility-Computer-Vision/
│
├── dataset/
│   ├── images/
│   ├── labels/
│   └── data.yaml
│
├── notebooks/
│   ├── dataset_analysis.ipynb
│   └── training.ipynb
│
├── results/
│
├── models/
│
├── new_images/
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

*The structure above is illustrative and should be aligned with the actual repository.*

## References

1. Ultralytics, YOLO Documentation: https://docs.ultralytics.com/
2. PyTorch Documentation: https://pytorch.org/docs/
3. CVAT Documentation: https://docs.cvat.ai/
4. OpenCV Documentation: https://docs.opencv.org/

---

**Project:** Computer Vision-Based Bus Stop Accessibility Analysis  
**Course:** COMP-5422 – Computer Vision and Image Analysis  
**Institution:** Lakehead University  
**Location:** Thunder Bay, Ontario, Canada
