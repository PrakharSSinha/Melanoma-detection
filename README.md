# Vision Transformer for Melanoma Classification

Binary classification of dermoscopic skin-lesion images (**benign vs. malignant**) with a Vision Transformer (ViT) built from scratch in TensorFlow/Keras.

This repository is the official code for the paper:

> **Vision Transformer and Attention-Based Melanoma Disease Classification**
> Prakhar Shobhit, Niraj Kumar
> *2023 4th International Conference on Communication, Computing and Industry 6.0 (C2I6)*, IEEE
> DOI: [10.1109/C2I659362.2023.10430697](https://doi.org/10.1109/C2I659362.2023.10430697)

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Xplore-blue)](https://doi.org/10.1109/C2I659362.2023.10430697)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
[![Notebook](https://img.shields.io/badge/Notebook-Kaggle%20%2F%20Jupyter-20BEFF?logo=kaggle&logoColor=white)](notebooks/melanoma-vit.ipynb)

---

## Highlights

- Pure-attention classifier: images are split into patches, linearly embedded, and processed by a Transformer encoder, with no convolutional layers.
- **91.2 % test accuracy** and **0.969 ROC-AUC** on 1,000 held-out images.
- Compared against CNN and XGBoost baselines in the paper.
- Full pipeline in one notebook: loading, preprocessing, augmentation, patch extraction, training, ROC and confusion-matrix evaluation.

## Paper at a glance

Melanoma is one of the deadliest skin cancers, and early diagnosis is critical. CNNs work well for lesion classification but can need complex designs and heavy compute. The paper explores whether the self-attention mechanism of ViTs can capture the fine-grained and long-range patterns in dermoscopic images that matter for telling melanoma from non-melanoma lesions.

### ViT classification workflow

![ViT workflow](<img width="634" height="438" alt="paper_fig1_vit_workflow" src="https://github.com/user-attachments/assets/b643fa2a-4684-4c58-940c-767f2feb45d6" />)

*Fig. 1 of the paper: the image is cut into patches, flattened and linearly projected, combined with position embeddings, and passed through a Transformer encoder, followed by an MLP head.*

### End-to-end pipeline

![Pipeline](assets/paper_fig2_pipeline.png)

*Fig. 2 of the paper: dataset, then preprocessing (resize, augment, normalize, split), patches, ViT with attention, final layers, benign/malignant output.*

### Attention

![Attention](assets/paper_fig3_attention.png)

*Fig. 3 of the paper: scaled dot-product attention (left) and multi-head attention (right).*

Core equations from the paper:

| | |
|---|---|
| Patch embedding | `x_i^emb = Reshape(Linear(x_i))` |
| Positional encoding | `x_i^emb = x_i^emb + PositionalEncoding(i)` |
| Scaled dot-product attention | `Attention(Q,K,V) = softmax(QKᵀ / √d_k) · V` |
| Multi-head attention | `Concat(head_1 … head_h) · W^O` |
| Feed-forward | `FFN(x) = ReLU(xW₁ + b₁)W₂ + b₂` |

---

## Dataset

[Melanoma Skin Cancer Dataset of 10,000 Images](https://www.kaggle.com/datasets/hasnainjaved/melanoma-skin-cancer-dataset-of-10000-images) (M. H. Javid, Kaggle, 2022).

| Split | Benign | Malignant | Total |
|---|---:|---:|---:|
| Train | 5,000 | 4,605 | 9,605 |
| Test | 500 | 500 | 1,000 |

Folder layout expected by the notebook:

```
melanoma_cancer_dataset/
├── train/
│   ├── benign/*.jpg
│   └── malignant/*.jpg
└── test/
    ├── benign/*.jpg
    └── malignant/*.jpg
```

Sample training images (random draw, resized to 32×32):

![Train samples](assets/samples_train.png)

## Method

**Preprocessing**

1. Images are read with OpenCV and resized to **32×32**.
2. Labels: `benign = 0`, `malignant = 1`.
3. Inside the model, a `Normalization` layer is adapted on the training set, then images are resized to **72×72**.
4. Augmentation (training): random horizontal flip, small random rotation (factor 0.02), random zoom (±20 %).

**Patch extraction**: each 72×72 image is split into 6×6 patches, giving 144 patches per image.

![Patches](assets/patches_16.png)

*Patch-grid illustration from the notebook (16×16 patches on a 100×100 view of one lesion).*

**Model**: standard ViT encoder implemented with Keras layers (`Patches`, `PatchEncoder`, `MultiHeadAttention`).

| Hyperparameter | Value |
|---|---|
| Input size / resized size | 32×32 / 72×72 |
| Patch size / patches per image | 6 / 144 |
| Projection dimension | 64 |
| Attention heads | 4 |
| Transformer layers | 8 |
| Transformer MLP units | [128, 64] |
| Classifier MLP head units | [2048, 1024] |
| Optimizer | AdamW (lr = 1e-3, weight decay = 1e-4) |
| Loss | Sparse categorical cross-entropy (from logits) |
| Batch size / epochs | 256 / 100 |
| Validation split | 10 % of training data |

---

## Results

| Metric | Value |
|---|---:|
| Train accuracy (epoch 100) | 97.8 % |
| Test accuracy | **91.2 %** |
| ROC-AUC | **0.969** |

### Confusion matrix (test set, n = 1,000)

![Confusion matrix](assets/confusion_matrix.png)

### ROC curve

![ROC](assets/roc_curve.png)

### Training curves

![Training curves](assets/training_curves.png)

### Comparison reported in the paper

| | CNN | XGB | **ViT (ours)** |
|---|---:|---:|---:|
| Precision | 0.81 | 0.81 | **0.88** |
| Recall | 0.89 | 0.86 | **0.95** |
| F1 score | 0.85 | 0.83 | **0.92** |
| Accuracy (%) | 85 | 83 | **91** |

| Prior work (same dataset) | F1 | Accuracy (%) |
|---|---:|---:|
| S. Sharma et al. | 0.882 | 88.20 |
| H. Balaha et al. | 0.820 | 96.06 |
| **Ours** | 0.92 | 91 |

> **Note on metrics:** precision, recall and F1 in the table above correspond to treating *benign* as the positive class (precision 479/546 ≈ 0.88, recall 479/500 ≈ 0.96). With *malignant* as the positive class, the same confusion matrix gives precision ≈ 0.95, recall ≈ 0.87 and F1 ≈ 0.91.
> Exact numbers differ slightly between training runs because of random initialisation and augmentation.

---

## Getting started

### 1. Clone

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Install

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Get the data

Download the dataset from Kaggle and place it so it matches the layout above, then update the paths at the top of the notebook:

```python
train_data = 'path/to/melanoma_cancer_dataset/train/'
test_data  = 'path/to/melanoma_cancer_dataset/test/'
```

The notebook was originally run on Kaggle, where these paths point to `/kaggle/input/...`.

### 4. Run

```bash
jupyter notebook notebooks/melanoma-vit.ipynb
```

Training for 100 epochs took about 5 minutes per epoch in the original run (CPU), so a GPU is strongly recommended.

---

## Repository structure

```
.
├── notebooks/
│   └── melanoma-vit.ipynb      # full pipeline: data, ViT, training, evaluation
├── paper/
│   └── Vision_Transformer_Melanoma_Classification.pdf
├── assets/                     # figures used in this README
├── requirements.txt
└── README.md
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{shobhit2023vit,
  title     = {Vision Transformer and Attention-Based Melanoma Disease Classification},
  author    = {Shobhit, Prakhar and Kumar, Niraj},
  booktitle = {2023 4th International Conference on Communication, Computing and Industry 6.0 (C2I6)},
  year      = {2023},
  publisher = {IEEE},
  doi       = {10.1109/C2I659362.2023.10430697}
}
```

## Acknowledgements

- Dataset: Muhammad Hasnain Javid, *Melanoma Skin Cancer Dataset of 10000 images*, Kaggle.
- Architecture follows the Vision Transformer design of Dosovitskiy et al., *An Image is Worth 16x16 Words*.

## Disclaimer

This project is for research and educational purposes only. It is **not** a medical device and must not be used for clinical diagnosis.

## Authors

- **Prakhar Shobhit**, Gautam Buddha University, Greater Noida
- **Niraj Kumar**, IIT (BHU), Varanasi
