# Generative AI-Assisted Expensive Feature Reconstruction for Network Intrusion Detection

## 1. Project Overview & Research Motivation

Network Intrusion Detection Systems (NIDS) often rely on rich traffic features that are expensive to collect in real time—such as deep packet inspection indicators, host-level authentication counters, and multi-connection sliding-window statistics. In contrast, basic connection metadata (duration, protocol, service, flag, byte counts) is cheap and universally available.

**Central Research Question:**  
Given inexpensive network connection features ($X$), can conditional generative models accurately reconstruct or sample the corresponding expensive features ($W$) by learning $P(W \mid X)$?

This framework implements and compares **five conditional generative architectures** alongside **statistical and discriminative baselines** on the **NSL-KDD99** benchmark dataset.

## 2. Dataset Source & Directory Setup

- **Dataset:** NSL-KDD99 ([Kaggle NSL-KDD99](https://www.kaggle.com/datasets/kaggleprollc/nsl-kdd99-dataset?resource=download))
- **Local Directory:** `NSL-KDD99/` (untouched original files: `KDDTrain+.txt`, `KDDTest+.txt`, `KDDTrain+_20Percent.txt`, `KDDTest-21.txt`, and `.arff` equivalents)
- **Official Split:** `KDDTrain+.txt` (125,973 rows) and `KDDTest+.txt` (22,544 rows), never merged prior to splitting or preprocessing.

## 3. Feature Definitions ($X$ vs $W$)

Feature definitions and rationales are stored in `data/feature_mapping.json` (with an alternative `minimal_header_only` grouping for sensitivity analysis):

- **Inexpensive Features ($X$, 9 features):** `duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes`, `land`, `wrong_fragment`, `urgent`.
- **Expensive Features ($W$, 32 features):** Content/application features (`hot`, `num_failed_logins`, `logged_in`, `num_compromised`, `root_shell`, `su_attempted`, `num_root`, `num_file_creations`, `num_shells`, `num_access_files`, `num_outbound_cmds`, `is_host_login`, `is_guest_login`) and time/host-based traffic aggregation features (`count`, `srv_count`, `serror_rate`, ..., `dst_host_srv_rerror_rate`).
- **Excluded from Generator Conditioning:** `class` (attack label, reserved strictly for downstream intrusion detection evaluation) and `difficulty_level`.

## 4. System Architecture

```mermaid
flowchart LR
    Raw["NSL-KDD99 Raw Files"] --> Split["Feature Split (X, W, Metadata)"]
    Split --> Prep["Train-Only Preprocessor (log1p + StandardScaler + OneHot)"]
    Prep --> Models["Conditional Generators P(W | X): CVAE, CGAN, WGAN-GP, U-Net Diff, Latent Diff"]
    Models --> Inv["Reversible Inverse Transform"]
    Inv --> Eval["Evaluation: Reconstruction, Distributional, Sampling, Downstream IDS"]
    Eval --> UI["Streamlit Interactive Dashboard"]
```

## 5. Generative Models & Baselines Implemented

1. **Conditional VAE (`src/models/vae.py`):** Learns $q(z \mid X, W)$ and $p(W \mid X, z)$ with MSE + BCE reconstruction loss and annealed KL divergence.
2. **Conditional GAN (`src/models/gan.py`):** Alternating generator $G(X, z) \to W$ and discriminator $D(X, W)$ with label smoothing and feature matching.
3. **Conditional WGAN-GP (`src/models/wgan.py`):** Wasserstein critic with gradient penalty ($\lambda=10$) and configurable critic iterations.
4. **U-Net Conditional Diffusion (`src/models/unet_diffusion.py`):** Tabular residual U-Net with skip connections, sinusoidal time embeddings, cosine/linear beta schedules, and DDPM/DDIM sampling.
5. **Stable Diffusion-Inspired Tabular Latent Diffusion (`src/models/stable_diffusion.py`):** Compresses $W \to z_w$ via a tabular autoencoder and performs conditional diffusion $(z_t, t, X) \to \epsilon$ in the learned latent space (no external pretrained image weights).
6. **Baselines (`src/models/baselines.py`):** Mean imputation, Median imputation, Random Forest multi-output regressor/classifier, Multi-output MLP, and $X$-only Intrusion Detection Classifier.

## 6. Installation & Environment Setup (`uv`)

```bash
uv sync
```

PyTorch CUDA compatibility is configured in `pyproject.toml` (`cu124` index).

## 7. CLI Workflow

### Prepare Dataset & Preprocessing
```bash
uv run python -m src.data.feature_split
```

### Train Baselines
```bash
uv run python -m src.training.train_baselines
```

### Train Individual Generative Models (or All Sequentially)
```bash
uv run python -m src.training.train_vae
uv run python -m src.training.train_gan
uv run python -m src.training.train_wgan
uv run python -m src.training.train_unet_diffusion
uv run python -m src.training.train_stable_diffusion
uv run python -m src.training.train_all
```

### Evaluate All Models & Generate Reports/Plots
```bash
uv run python -m src.evaluation.evaluate
```

### Launch Interactive Streamlit Dashboard
```bash
uv run streamlit run ui/app.py
```

### Run Automated Tests
```bash
uv run pytest -v
```

## 8. Example Inference

```python
import pandas as pd
from src.inference.predict import predict_from_raw_X

x_sample = pd.read_csv("data/test/X_test.csv").iloc[[0]]
result = predict_from_raw_X("vae", x_sample, num_samples=10)
print(result["mean_df"])
```

## 9. Evaluation Metrics

- **Numerical $W$:** MSE, RMSE, MAE, $R^2$, MAPE (on non-zero targets).
- **Binary $W$:** Accuracy, Precision, Recall, F1-score, ROC-AUC.
- **Distributional Fidelity:** Wasserstein distance, Kolmogorov-Smirnov statistic, Jensen-Shannon divergence, mean/variance differences, correlation matrix Frobenius difference.
- **Conditional Sampling:** Multi-sample standard deviation and 90% prediction interval coverage.
- **Downstream Intrusion Detection:** Accuracy, Precision, Recall, F1, and ROC-AUC using $X$ alone, $X + W_{\text{actual}}$, and $X + W_{\text{generated}}$.

## 10. Project Structure

- `NSL-KDD99/`: Original dataset files.
- `configs/`: YAML configurations (`data.yaml`, `training.yaml`, `models.yaml`).
- `data/`: `feature_mapping.json`, `preprocessing_metadata.json`, `train/`, `test/`, `processed/`.
- `models/`: Saved checkpoints (`best.pt`, `final.pt`, `model_config.json`, `training_metadata.json`, `training_history.json`).
- `src/`: Modular `data/`, `models/`, `training/`, `evaluation/`, `inference/`, and `utils/` packages.
- `ui/`: Streamlit dashboard (`ui/app.py` and `ui/components/`).
- `experiments/`: Consolidated CSVs, JSON summaries, per-feature metrics, and plots.
- `tests/`: Automated pytest suite.

## 11. Hardware Requirements, Limitations & Future Work

- **Hardware:** Configured with a `"lightweight"` profile in `configs/training.yaml` suitable for 4 GB VRAM GPUs (e.g., NVIDIA RTX 3050 Ti Laptop GPU) and a `"full"` profile for larger GPUs.
- **Limitations:** Tabular diffusion inference is slower than single-pass CVAE/GAN models; rare count features in NSL-KDD99 exhibit extreme skewness; $W$ features with zero training variance (e.g., `num_outbound_cmds`) have undefined $R^2$.
- **Future Directions:** Sensitivity analysis across alternative $X/W$ splits (`minimal_header_only`), multi-seed statistical aggregation, and class-conditioned or anomaly-score-guided generation.
