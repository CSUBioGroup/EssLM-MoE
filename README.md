# 🚀 Title: EssLM-MoE


## 📑 Table of Contents
This repository contains the PyTorch implementation of EssLM-MoE.
- [⚙️ Requirements](#️-requirements)
- [💾 Data Preparation](#-data-preparation)
- [🚀 Training](#-training)
  - [Simple Training](#simple-training)
  - [Custom Training & Hyperparameter Tuning](#custom-training--hyperparameter-tuning)
- [📜 Citation](#-citation)
- [📄 License](#-license)

---

## ⚙️ Requirements

1.  **Clone the repository** 📂
    ```bash
    git clone <REPOSITORY_URL>
    cd <REPOSITORY_FOLDER>
    ```

2.  **Create and activate the Conda environment** 🐍
    ```bash
    # Create the conda environment with Python 3.9
    conda create -n esslm_moe python=3.9

    # Activate the newly created environment
    conda activate esslm_moe
    ```

3.  **Install dependencies** 📦
    ```bash
    # Install all required packages from requirements.txt
    pip install -r requirements.txt
    ```

---

## 💾 Data Preparation

This section provides a step-by-step guide to download and set up the dataset.

### Step 1: Download the Dataset

The **train and test data**, which contain different protein information extracted by OntoProtein, ProtTrans, and ESMFold, and **5 trained models** can be downloaded from the original source.

*   **Source:** [Baidu Netdisk](https://pan.baidu.com/s/1hW5-Jyvol3cgCXeBga7eUw)
*   **Access Code:** `essl`

---

### Step 2: Organize the Data

After downloading, you must place the extracted feature files (`.pkl` files) into the `/data` folder in the project's root directory. The final `esslm-moe` directory structure should look like this:

```
esslm-moe/
├── data/
│   ├── final_onto_data1.pkl
│   ├── final_prot_data1.pkl
│   ├── final_esm_data1.pkl
│   ├── final_label_data1.pkl
│   └── ... (other data files if any)
├── activations.py
├── config_moe.py
├── model_moe.py
├── sparse_moe.py
├── train.py
└── README.md
```
⚠️ **Important**: The model expects the feature files to be named and located exactly as shown above.

---

## 🚀 Training

With the data correctly placed, you can start training the model.

### Simple Training

To train the model with the default hyperparameters defined in `train.py`, simply run the following command:

```bash
python train.py
```
The script will handle the 5-fold cross-validation, train the model, evaluate it, and save the best models to the `./saved_models_moe` directory.

### Custom Training & Hyperparameter Tuning

For advanced users and researchers, you can easily experiment with different hyperparameters by modifying the `param_grid` dictionary at the bottom of the `train.py` script.

**Example `param_grid` in `train.py`:**
```python
    param_grid = {
        'lr': [0.0001],
        'batch_size': [64],
        'optimizer': ['Adam'],
        'kernel_size_onto': [5],
        'kernel_size_prot': [5],
        'kernel_size_esm': [5],
        'T': [5],
        'dropout': [0.3],
        'filter': [10],
    }
```
You can add more values to the lists to perform a grid search over different configurations (e.g., `'lr': [0.0001, 0.0005]`).

---

## 📜 Citation

If you use ComLMEss-MoE in your research, please consider citing our work.
```
(Citation details will be provided here upon publication)
```

---

## 📄 License

This project is licensed under the.
