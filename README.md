# Image Classification on Remote Sensing Data using ResNet50

This repository provides a comprehensive pipeline for classifying multimodal remote sensing imagery—specifically focusing on Synthetic Aperture Radar (SAR) and Multispectral (MS) satellite data—using the ResNet50 architecture and Transfer Learning techniques.

## Project Overview
Remote sensing image classification is a critical task in Earth observation, enabling land-cover mapping and environmental monitoring. This project leverages the **ResNet50** model, pre-trained on ImageNet, to extract high-level spatial features from satellite datasets. By utilizing transfer learning, the model achieves high accuracy even with the unique spectral characteristics of remote sensing data.


### Key Features
* **Multimodal Integration:** Support for SAR and Multispectral data processing.
* **Transfer Learning:** Fine-tuning a pre-trained ResNet50 for domain-specific satellite imagery.
* **Preprocessing Pipeline:** Handling of high-dimensional remote sensing formats and normalization.
* **Evaluation Metrics:** Comprehensive reporting including Accuracy, Precision, Recall, and Confusion Matrices.

---

## System Architecture

The following block diagram illustrates the end-to-end workflow of the project, from data ingestion to classification output.


1.  **Data Acquisition:** Loading SAR/Multispectral datasets.
2.  **Preprocessing:** Resizing, normalization, and data augmentation (rotations, flips).
3.  **Feature Extraction:** Leveraging the convolutional layers of ResNet50.
4.  **Classification Head:** Custom fully connected layers adapted for the specific number of land-cover classes.
5.  **Output:** Predicted class labels and performance visualization.

---

## Getting Started

### Prerequisites
* Python 3.8 or higher
* NVIDIA GPU with CUDA support (recommended for training)

### Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/karthikey-yadav/Image-classification-on-remote-sensing-data-using-ResNet50.git
    cd Image-classification-on-remote-sensing-data-using-ResNet50
    ```

2.  **Create a Virtual Environment (Optional but recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install Required Packages:**
    This project requires common data science and deep learning libraries. Install them using the provided `requirements.txt` or via pip:
    ```bash
    pip install torch torchvision torchaudio
    pip install opencv-python pandas matplotlib scikit-learn
    ```

---

## Usage

### 1. Data Preparation
Organize your dataset in the following directory structure:
```text
/data
    /train
        /class_1
        /class_2
    /val
        /class_1
        /class_2
```

### 2. Training
To begin fine-tuning the ResNet50 model, run:
```bash
python train.py --epochs 25 --batch_size 32 --lr 0.001
```

### 3. Evaluation
Evaluate the model on the test set and generate a classification report:
```bash
python evaluate.py --model_path ./models/best_model.pth
```

---

## Results
The model demonstrates robust performance on complex satellite scenes. Detailed metrics and loss/accuracy curves are stored in the `results/` directory after training.

---

## License
Distributed under the MIT License. See `LICENSE` for more information.

## Contact
**Godha Karthikeyan Yadav** - [GitHub Profile](https://github.com/karthikey-yadav)
