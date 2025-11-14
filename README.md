[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/zY8cywfR)
# Project 2

This is an **individual assignment**.

## Code Implementation & Technical Report

The final deliverables include a 4-page IEEE-format report, code implementation and a detailed GitHub readme file.

## Dataset - Ships Dataset
The dataset you will be working with is available for download in Canvas: [````ships_dataset````](https://ufl.instructure.com/courses/540998/files/folder/Projects/Project%202).

## Edit this READ-ME

## 🛰️ Ship Detection using Satellite Images
**Using Logistic Regression, Random Forest, and Linear SVC with and without Dimensionality Reduction (PCA, Isomap, LLE)**

## 📘 Overview

This project aims to detect ships from satellite images using classical machine learning algorithms.
Different dimensionality reduction techniques — PCA, Isomap, and LLE (Locally Linear Embedding) — are compared to analyze their effects on model performance.

The models are trained on the ships dataset, which contains both ship and non-ship image patches, and the best-performing model is used to detect ships in full satellite scenes.

## 📂 Dataset Information

Dataset Link: [Google Drive Folder](https://drive.google.com/drive/folders/1p8jlYPzYilS4sA43ABCzyCqWDzzU0EfN?usp=drive_link)

The dataset includes:

```bash
ships_dataset/
├── ship_data.npy       # Image feature vectors
├── ship_labels.npy     # Labels (1 = ship, 0 = no ship)
└── scenes/             # Full satellite images for final ship detection

Trained_saved_model/    # Pretrained model files (.joblib)
Test_saved_dataset/     # Saved test datasets
```
You can directly download these resources and run the project locally.

### Using Pretrained Models and Saved Datasets

After downloading the `Trained_saved_model/` and `Test_saved_dataset/` folders, make sure to move **all files** into the main project directory (where your Jupyter Notebook or Python scripts are located). This ensures that the scripts can correctly locate the datasets and pretrained models for testing or further predictions.

## ⚙️ Environment Setup

- Clone or download this repository.
- Create and activate a conda environment:
```bash
conda create -n shipdetect python=3.10
conda activate shipdetect
```
- Install dependencies:
```bash
pip install -r requirements.txt
```
- Run the Jupyter Notebook or Python scripts.

## 🧠 Algorithms Used

Three classifiers were trained and evaluated:
- **Logistic Regression**
- **Random Forest Classifier**
- **Linear SVM (LinearSVC)**

Each classifier was trained under three conditions:
- **Without Dimensionality Reduction (Baseline)**
- **With PCA (Principal Component Analysis)**
- **With Manifold Learning Techniques**
  - **Isomap**
  - **Locally Linear Embedding (LLE)**

## 📊 Performance Comparison
All models were evaluated using:
- **F1-Score**
- **Accuracy**
- **Training and Testing Time**

| Classifier          | Method          | F1 Score    | Train Time (s) | Test Time (s) |
| ------------------- | --------------- | ----------- | -------------- | ------------- |
| Logistic Regression | Without DMR     | ...         | ...            | ...           |
| Random Forest       | PCA             | ...         | ...            | ...           |
| Random Forest       | Isomap *(Best)* | **Highest** | Low            | Fast          |
| Linear SVC          | LLE             | ...         | ...            | ...           |

## Best Performing Model

**Random Forest with Isomap**
- Achieved the highest F1 score
- Balanced training time and accuracy
- Used for final ship detection in full satellite scenes

## Visualizations
**Manifold Visualization**
- Isomap and LLE plots show clear separation between ship and non-ship regions in reduced 2D space.

**Misclassified Samples**
- Misclassified samples primarily occur where:
   - Ships are partially visible or small.
   - Background textures resemble ships (e.g., clouds, bright water patches).
- Future work can improve robustness with deep features and augmentation.

**Scene-level Detection**

Using the best trained model (Random Forest + Isomap), ship regions are highlighted in red when detected from full satellite scenes.
```bash
detect_ships_in_scene("ships_dataset/scenes/scene_1.jpg")
```
The function overlays red heatmaps where ships are predicted.

## 🧮 How to Run the Detection

- Make sure your image_dir and ships_dataset/scenes paths are set correctly.
- Load your best model:
  ```bash
  best_model = joblib.load("best_RandomForest_isomap.joblib")
  ```
- Run detection:
   ```bash
   detect_ships_in_scene("ships_dataset/scenes/scene_1.jpg")
   ```
- Output is saved automatically as:
  ```bash
  imgs_dir/ship_detection_scene.png
  ```

## 📁 Folder Structure
```bash
project/
│
├── results_reports/
│   ├── model_comparison_results.csv
│   ├── classification_reports.csv
│   ├── confusion_matrix_LogisticRegression.png
│   ├── confusion_matrix_RandomForest.png
│   ├── confusion_matrix_SVM.png
│   └── ...
│
├── plot_images/
│   ├── comparison_test_accuracy_isomap.png
│   ├── LLE_2D_Visualization.png
│   ├── Isomap_2D_Visualization.png
│   ├── PCA_2D_Visualization.png
│   ├── misclassified_samples.png
│   ├── ship_detection_scene.png
│   └── ...
│
├── requirements.txt
└── README.md
```

## 🚀 Next Steps to Improve
- Use deep learning–based feature extraction (e.g., ResNet, VGG) for better spatial understanding.
- Apply data augmentation (rotation, brightness, cropping) to improve generalization.
- Balance dataset if class imbalance exists to reduce model bias.
- Experiment with t-SNE or UMAP for nonlinear feature visualization.
- Further tune Isomap hyperparameters like n_neighbors for better manifold representation.

## 👨‍💻 Author
Satyabrata Das
