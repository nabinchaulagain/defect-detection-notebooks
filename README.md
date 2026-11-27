# Defect Detection in Manufacturing: Comparing SVM, CNN, and Transfer Learning

CAP 5605 Group 1 notebooks for image-level defect classification on KolektorSDD2.

| Notebook | Contents |
|---|---|
| `00_data_audit.ipynb` | Checks the archive and derives image labels from the masks |
| `01_svm_linear_lbp.ipynb` | First baseline: LBP features with a linear SVM |
| `02_svm_rbf_lbp.ipynb` | LBP features with an RBF SVM |
| `03_svm_rbf_lbp_edge.ipynb` | LBP + edge features with an RBF SVM (final SVM) |
| `04_cnn.ipynb` | CNN trained from scratch (final CNN) |
| `05_resnet18.ipynb` | ResNet-18 transfer learning (final transfer model) |
| `06_final_evaluation.ipynb` | Compares the 3 final models on the official test split |

Each model notebook ends with its official test result. `models/` holds the CNN and ResNet-18 checkpoints used for the test results, so `06_final_evaluation.ipynb` runs without retraining.

## Setup

1. Download `KolektorSDD2.zip` from [ViCoS Laboratory](https://www.vicos.si/resources/kolektorsdd2/) (CC BY-NC-SA 4.0).
2. Place it at `data/KolektorSDD2.zip`.
3. Install the packages with `pip install -r requirements.txt` (versions the notebooks were run with).
4. Run the notebooks from the repository root.

Running `04_cnn.ipynb` or `05_resnet18.ipynb` from the top retrains the model and overwrites its checkpoint in `models/`.
