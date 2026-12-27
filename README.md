

## 🛰️ Ship Detection using Satellite Images
**Using Logistic Regression, Random Forest, and Linear SVC with and without Dimensionality Reduction (PCA, Isomap, LLE)**

## Overview

This project aims to detect ships from satellite images using classical machine learning algorithms.
Different dimensionality reduction techniques — PCA, Isomap, and LLE (Locally Linear Embedding) — are compared to analyze their effects on model performance.

The models are trained on the ships dataset, which contains both ship and non-ship image patches, and Random Forest with Isomap is used to detect ships in full satellite scenes.

## Dataset Information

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

## Environment Setup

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

## Algorithms Used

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

## Performance Comparison
All models were evaluated using:
- **F1-Score**
- **Accuracy**
- **Training and Testing Time**

Results on the 800 test patches (600 without a ship, 200 with one), sorted by accuracy:

| Classifier | Features | Accuracy | F1 (ship class) | Train time (s) | Test time (s) |
|---|---|---|---|---|---|
| **Random Forest** | **PCA** | **96.88%** | **0.935** | 47.35 | 0.12 |
| Random Forest | Without reduction | 95.75% | 0.909 | 20.57 | 0.15 |
| Random Forest | Isomap | 94.25% | 0.881 | 284.72 | 5.27 |
| Random Forest | LLE | 93.50% | 0.865 | 561.59 | 2.81 |
| Logistic Regression | PCA | 92.75% | 0.857 | 40.51 | 0.11 |
| Linear SVM | PCA | 92.63% | 0.848 | 32.72 | 0.09 |
| Linear SVM | LLE | 92.50% | 0.835 | 303.52 | 2.90 |
| Logistic Regression | Without reduction | 92.25% | 0.858 | 892.82 | 0.13 |
| Logistic Regression | Isomap | 90.38% | 0.801 | 174.98 | 5.67 |
| Linear SVM | Without reduction | 90.00% | 0.819 | 301.42 | 0.12 |
| Logistic Regression | LLE | 89.63% | 0.748 | 321.02 | 3.03 |
| Linear SVM | Isomap | 88.13% | 0.726 | 165.47 | 7.27 |

Accuracy and times come from the CSV files in `results_reports/`. The F1 scores here are for the ship class, calculated the same way for every model from the confusion matrices in `plot_images/`. The CSV files for Isomap and LLE store a weighted F1 instead, which is higher and can't be compared with the others.

## Best Performing Model

**Random Forest with PCA**
- Highest accuracy (96.88%, 775 of 800 test patches) and highest F1 score (0.935)
- Only 4 false alarms and 21 missed ships
- Much faster to test than Isomap or LLE

**Random Forest with Isomap** (94.25%) is the model used for ship detection in full satellite scenes.

## Visualizations
**Manifold Visualization**
- Isomap and LLE plots show clear separation between ship and non-ship regions in reduced 2D space.

**Misclassified Samples**
- Misclassified samples primarily occur where:
   - Ships are partially visible or small.
   - Background textures resemble ships (e.g., clouds, bright water patches).
- Future work can improve robustness with deep features and augmentation.

**Scene-level Detection**

Using Random Forest + Isomap, ship regions are highlighted in red when detected from full satellite scenes.
```bash
detect_ships_in_scene("ships_dataset/scenes/scene_1.jpg")
```
The function overlays red heatmaps where ships are predicted.

## How to Run the Detection

- Make sure your image_dir and ships_dataset/scenes paths are set correctly.
- Load the scene model:
  ```bash
  best_model = joblib.load("best_RF_isomap.joblib")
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

## Next Steps to Improve
- Use deep learning–based feature extraction (e.g., ResNet, VGG) for better spatial understanding.
- Apply data augmentation (rotation, brightness, cropping) to improve generalization.
- Balance dataset if class imbalance exists to reduce model bias.
- Experiment with t-SNE or UMAP for nonlinear feature visualization.
- Further tune Isomap hyperparameters like n_neighbors for better manifold representation.

## Author
Satyabrata Das
