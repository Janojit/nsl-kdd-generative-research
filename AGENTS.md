# AGENTS.md
# Research Project: Generative AI-Assisted Expensive Feature Reconstruction for Network Intrusion Detection

## 1. Project Overview

### Objective

Develop an experimental framework using the NSL-KDD99 dataset to investigate whether generative models can reconstruct expensive-to-obtain network traffic features from inexpensive features.

The central research question is:

**Given inexpensive network connection features (X), can generative models accurately estimate or generate the corresponding expensive features (W)?**

The project will investigate and compare the following generative architectures:

1. Variational Autoencoder (VAE)
2. Generative Adversarial Network (GAN)
3. Wasserstein GAN (WGAN)
4. U-Net-based Conditional Diffusion Model
5. Stable Diffusion-inspired Conditional Tabular Diffusion Model

All models must be conditional: they receive X as input and generate W.

The implementation must be reproducible, modular, well-documented, and suitable for subsequent statistical research.

### Dataset

Source: https://www.kaggle.com/datasets/kaggleprollc/nsl-kdd99-dataset?resource=download

The dataset has already been downloaded and is stored locally in:

`NSL-KDD99/`

Do not download the dataset again unless the existing files are missing or corrupted.

First inspect the directory structure and identify the available training and testing files.

Common NSL-KDD filenames include:

- KDDTrain+.txt
- KDDTest+.txt
- KDDTrain+_20Percent.txt
- KDDTest-21.txt

Use the official training and testing split wherever available.

Never combine training and testing data before splitting or preprocessing.

---

## 2. Research Design: Feature Selection

The first major task is to separate the original dataset features into two groups:

- X: Inexpensive features available for every network connection.
- W: Expensive features that require additional monitoring, inspection, or computational resources.

The selection should be motivated by the practical cost of collecting network traffic information, not simply by statistical feature importance.

### 2.1 Proposed X Features

Use the following features as the initial inexpensive feature group.

| Feature | Reason |
|---|---|
| duration | Basic connection duration |
| protocol_type | Basic protocol metadata |
| service | Connection service information |
| flag | Connection status |
| src_bytes | Source-to-destination bytes |
| dst_bytes | Destination-to-source bytes |
| land | Basic connection indicator |
| wrong_fragment | Basic packet metadata |
| urgent | Basic packet metadata |

### 2.2 Proposed W Features

Use the following features as the initial expensive feature group.

| Feature | Reason |
|---|---|
| hot | Application-level suspicious activity |
| num_failed_logins | Authentication monitoring |
| logged_in | Authentication state |
| num_compromised | Compromise-related inspection |
| root_shell | Privilege escalation monitoring |
| su_attempted | Privilege escalation monitoring |
| num_root | Root activity |
| num_file_creations | File-system activity |
| num_shells | Shell activity |
| num_access_files | Sensitive file access |
| num_outbound_cmds | Outbound command activity |
| is_host_login | Host-level authentication |
| is_guest_login | Guest authentication |
| count | Connection aggregation |
| srv_count | Service-level aggregation |
| serror_rate | Connection error statistics |
| srv_serror_rate | Service error statistics |
| rerror_rate | Connection rejection statistics |
| srv_rerror_rate | Service rejection statistics |
| same_srv_rate | Service consistency statistics |
| diff_srv_rate | Service diversity statistics |
| srv_diff_host_rate | Host diversity statistics |
| dst_host_count | Destination host aggregation |
| dst_host_srv_count | Destination service aggregation |
| dst_host_same_srv_rate | Destination service consistency |
| dst_host_diff_srv_rate | Destination service diversity |
| dst_host_same_src_port_rate | Source port statistics |
| dst_host_srv_diff_host_rate | Destination host diversity |
| dst_host_serror_rate | Destination error statistics |
| dst_host_srv_serror_rate | Destination service error statistics |
| dst_host_rerror_rate | Destination rejection statistics |
| dst_host_srv_rerror_rate | Destination service rejection statistics |

### 2.3 Excluded Features

Initially exclude:

- class
- difficulty_level (if present)

These are labels or dataset metadata, not generated network measurements.

Keep the attack label separately for downstream analysis.

Do not include attack labels as inputs to the conditional generators in the primary experiment.

### 2.4 Feature Group Validation

Before finalizing the feature groups:

1. Verify all selected columns exist.
2. Check for duplicate columns.
3. Check missing values.
4. Check feature distributions.
5. Calculate descriptive statistics.
6. Document why each feature belongs to X or W.
7. Save the feature mapping to a JSON configuration file.

Create:

`data/feature_mapping.json`

The feature mapping must be configurable so that future experiments can easily modify X and W.

Also provide an alternative feature grouping configuration if needed for sensitivity analysis.

---

## 3. Project Directory Structure

Maintain the following structure:

```text
NSL-KDD-Generative-Research/
│
├── NSL-KDD99/
│   └── Original downloaded dataset files
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   │   ├── X_train.csv
│   │   ├── W_train.csv
│   │   └── metadata_train.csv
│   ├── test/
│   │   ├── X_test.csv
│   │   ├── W_test.csv
│   │   └── metadata_test.csv
│   ├── feature_mapping.json
│   └── preprocessing_metadata.json
│
├── models/
│   ├── vae/
│   ├── gan/
│   ├── wgan/
│   ├── unet_diffusion/
│   └── stable_diffusion/
│
├── src/
│   ├── data/
│   │   ├── load_dataset.py
│   │   ├── feature_split.py
│   │   ├── preprocessing.py
│   │   └── dataset.py
│   │
│   ├── models/
│   │   ├── base.py
│   │   ├── vae.py
│   │   ├── gan.py
│   │   ├── wgan.py
│   │   ├── unet_diffusion.py
│   │   └── stable_diffusion.py
│   │
│   ├── training/
│   │   ├── train_vae.py
│   │   ├── train_gan.py
│   │   ├── train_wgan.py
│   │   ├── train_unet_diffusion.py
│   │   ├── train_stable_diffusion.py
│   │   └── trainer.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── evaluate.py
│   │   ├── visualization.py
│   │   └── statistical_tests.py
│   │
│   ├── inference/
│   │   └── predict.py
│   │
│   └── utils/
│       ├── config.py
│       ├── seed.py
│       ├── logger.py
│       └── checkpoint.py
│
├── ui/
│   ├── app.py
│   ├── components/
│   │   ├── comparison.py
│   │   ├── prediction.py
│   │   ├── feature_comparison.py
│   │   └── visualizations.py
│   └── assets/
│
├── configs/
│   ├── data.yaml
│   ├── training.yaml
│   └── models.yaml
│
├── experiments/
│   ├── results/
│   ├── plots/
│   ├── logs/
│   └── metrics/
│
├── tests/
│
├── pyproject.toml
├── uv.lock
├── README.md
└── AGENT.md
```

Keep the original downloaded dataset untouched.

Generated datasets, trained models, and experimental results must be stored separately.

---

## 4. Data Processing Pipeline

Implement a reproducible data processing pipeline.

### Step 1: Dataset Loading

- Read the original training and testing datasets.
- Assign the correct NSL-KDD column names.
- Handle files with or without headers.
- Verify that training and testing schemas match.
- Preserve the original attack labels.
- Preserve difficulty_level separately if available.

### Step 2: Feature Separation

Extract:

```python
X_train = train_data[X_FEATURES]
W_train = train_data[W_FEATURES]

X_test = test_data[X_FEATURES]
W_test = test_data[W_FEATURES]
```

Save all four datasets in the appropriate directories.

Save metadata separately.

Ensure that the original row order is preserved so that every X observation corresponds to the correct W observation.

### Step 3: Preprocessing

Implement separate preprocessing pipelines for:

- Numerical X features
- Categorical X features
- Numerical W features
- Binary W features

Recommended methods:

- Numerical features: StandardScaler or MinMaxScaler.
- Categorical features: OneHotEncoder.
- Binary features: Preserve binary representation.
- Skewed numerical features: Investigate log1p transformation where appropriate.

Fit preprocessing transformations using training data only.

Apply the same fitted transformations to testing data.

Never fit scalers or encoders on the complete dataset.

Save fitted preprocessing objects using joblib.

Ensure that every generative model operates on compatible numerical representations.

Maintain a reversible transformation pipeline to recover original feature values.

### Step 4: Data Validation

Verify:

- No unintended missing values.
- No train/test leakage.
- Correct X/W dimensions.
- Correct row alignment.
- Valid categorical encodings.
- Valid numerical ranges.

Produce a preprocessing report.

---

## 5. Generative Model Development

All five models must implement the same conditional generation interface.

```python
class BaseConditionalGenerator:

    def train(self, train_loader, validation_loader):
        pass

    def generate(self, X):
        pass

    def save(self, path):
        pass

    def load(self, path):
        pass
```

Each model must learn:

P(W | X)

The input is X and the output is generated W.

Do not train unconditional models.

### 5.1 Conditional Variational Autoencoder (CVAE)

Implement a Conditional Variational Autoencoder.

Architecture:

Encoder:

- Input: X and W.
- Fully connected layers.
- Latent mean.
- Latent log variance.

Decoder:

- Input: X and sampled latent representation.
- Fully connected layers.
- Output: W.

Training objective:

- Reconstruction loss.
- KL divergence.

The model must learn:

q(z | X, W)

and:

p(W | X, z)

Use a suitable reconstruction loss depending on the feature type.

For numerical features use MSE or Gaussian negative log-likelihood.

For binary features use binary cross-entropy.

For categorical features use an appropriate categorical likelihood if they are modeled separately.

At inference, provide X and sample z from the learned prior.

Save the best checkpoint based on validation performance.

### 5.2 Conditional GAN

Implement a Conditional GAN.

Generator:

- Input: X and random noise z.
- Output: generated W.

Discriminator:

- Input: X and either real W or generated W.
- Output: real/fake probability.

The generator must learn:

G(X, z) → W

The discriminator must distinguish between:

(X, W_real)

and:

(X, W_generated)

Use alternating generator and discriminator training.

Monitor generator and discriminator losses.

Prevent mode collapse where possible.

### 5.3 Conditional WGAN-GP

Implement a Conditional Wasserstein GAN with Gradient Penalty.

Generator:

G(X, z) → W

Critic:

D(X, W) → Real-valued score

Implement:

- Wasserstein critic objective.
- Gradient penalty.
- Multiple critic updates per generator update.
- Configurable critic update ratio.
- Training stability monitoring.

Use gradient penalty instead of weight clipping.

Monitor Wasserstein estimates and gradient penalty throughout training.

### 5.4 U-Net-Based Conditional Diffusion Model

Implement a conditional diffusion model adapted to tabular feature vectors.

Do not use image-shaped input artificially.

Use a one-dimensional or fully connected U-Net architecture suitable for tabular feature representations.

Forward process:

Gradually add Gaussian noise to W.

Conditioning:

Use X as a conditioning vector.

Denoising network:

Input:

- Noisy W at timestep t.
- X.
- Time embedding.

Output:

- Predicted noise.

Train the model using a noise-prediction objective.

During inference:

1. Sample random noise.
2. Provide X as conditioning.
3. Iteratively denoise.
4. Generate W.

Implement configurable:

- Number of diffusion steps.
- Beta schedule.
- Hidden dimensions.
- Time embedding dimensions.
- Sampling strategy.

Start with DDPM sampling.

Optionally investigate DDIM sampling for faster inference.

### 5.5 Stable Diffusion-Inspired Conditional Tabular Model

Implement a Stable Diffusion-inspired architecture for tabular data.

Important:

Traditional Stable Diffusion is designed for image generation and should not be applied directly to NSL-KDD feature vectors.

Adapt the latent diffusion concept.

Architecture:

1. Train an encoder to map W into a compact latent representation.
2. Train a decoder to reconstruct W from the latent representation.
3. Train a conditional diffusion model in the learned latent space.
4. Condition the diffusion model on X.
5. Generate latent representations conditioned on X.
6. Decode the generated latent representations into W.

The architecture should be:

W → Encoder → z

Then:

(z, X) → Conditional Latent Diffusion

Finally:

Generated z → Decoder → Generated W

Use a suitable latent autoencoder architecture.

Ensure that the latent representation preserves important feature characteristics.

Clearly document that this is a Stable Diffusion-inspired tabular latent diffusion model, not a pretrained image Stable Diffusion implementation.

Do not require external pretrained Stable Diffusion weights.

---

## 6. Training Requirements

Use PyTorch as the primary deep learning framework.

Training must be configurable.

Implement:

- Reproducible random seeds.
- Training/validation split from training data only.
- Configurable batch size.
- Configurable learning rate.
- Configurable epochs.
- Early stopping where appropriate.
- Learning rate scheduling.
- Checkpoint saving.
- Training logs.
- Loss visualization.
- GPU detection.

Use CUDA automatically when available.

The current development environment may have limited GPU memory. Avoid unnecessarily large architectures.

Provide a lightweight configuration for local experimentation and a larger configuration for more powerful hardware.

### Model Checkpoints

Save each model under:

```text
models/
```

Each model directory should contain:

- Best model checkpoint.
- Final checkpoint.
- Model configuration.
- Training metadata.
- Preprocessing reference.
- Training history.

The inference code must be able to load a saved model without retraining.

---

## 7. Model Evaluation

The primary goal is to evaluate how accurately each model generates expensive features W from inexpensive features X.

Evaluate all models using the same test observations.

### 7.1 Reconstruction Metrics

For numerical W features:

- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- Mean Absolute Error (MAE).
- R².
- Mean Absolute Percentage Error only where mathematically appropriate.

For binary W features:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC where applicable.

For categorical features:

- Accuracy.
- Macro F1.
- Weighted F1.

Report metrics for each feature and overall.

### 7.2 Distributional Metrics

Since these are generative models, pointwise prediction metrics alone are insufficient.

Evaluate whether generated W preserves the conditional distribution of real W.

Consider:

- Wasserstein distance.
- Kolmogorov-Smirnov statistic.
- Jensen-Shannon divergence.
- Correlation matrix similarity.
- Mean and variance differences.
- Distribution plots.

For conditional evaluation, compare generated and actual W among observations with comparable X characteristics.

Do not interpret unconditional distribution similarity as proof of good conditional generation.

### 7.3 Conditional Sampling Evaluation

Generate multiple samples for each X.

Evaluate:

- Diversity of generated W.
- Conditional variance.
- Calibration of predictive intervals.
- Coverage of prediction intervals.
- Reliability of generated feature distributions.

For CVAE, GAN, WGAN, and diffusion models, support stochastic generation.

Also provide deterministic prediction using repeated sampling and suitable aggregation.

### 7.4 Downstream Intrusion Detection Evaluation

Investigate whether generated expensive features are useful for network intrusion detection.

Train a downstream classifier using:

1. X only.
2. X + actual W.
3. X + generated W from CVAE.
4. X + generated W from GAN.
5. X + generated W from WGAN.
6. X + generated W from U-Net diffusion.
7. X + generated W from latent diffusion.

Use identical train/test splits.

Report:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

For the primary downstream experiment, the generator must not receive the attack label.

The downstream classifier can use the attack label as its supervised training target.

Use the NSL-KDD original training and testing partition.

Avoid leakage from generated features or preprocessing.

### 7.5 Baselines

Implement at least these baselines:

- Mean/median imputation.
- Random Forest regression/classification for W.
- Multi-output MLP.
- X-only intrusion detection classifier.

These baselines are necessary to establish whether complex generative models actually provide value.

### 7.6 Statistical Comparison

Where possible, run multiple random seeds.

Report mean and standard deviation.

Use paired comparisons on identical test observations.

Consider bootstrap confidence intervals and suitable statistical tests.

Do not claim one model is significantly better based on a single run.

---

## 8. Experiment Tracking and Results

Save all experiment results in:

```text
experiments/
```

Generate:

- Training loss curves.
- Validation loss curves.
- Model comparison charts.
- Feature-wise prediction charts.
- Actual versus generated scatter plots.
- Distribution comparison plots.
- Correlation heatmaps.
- Downstream classification comparison charts.

Create a consolidated CSV:

`experiments/results/model_comparison.csv`

Suggested columns:

```text
model
mse
rmse
mae
r2
binary_f1
categorical_f1
wasserstein_distance
training_time
inference_time
```

Use appropriate metric fields for each model type. Do not force irrelevant metrics into the comparison.

Generate a JSON summary for the UI.

---

## 9. Interactive Web UI

Develop an interactive dashboard using Streamlit.

The application must be accessible locally.

Run:

```bash
uv run streamlit run ui/app.py
```

The UI must have the following sections.

### 9.1 Dashboard Overview

Display:

- Dataset summary.
- Number of training observations.
- Number of testing observations.
- Number of X features.
- Number of W features.
- Available trained models.
- Overall experiment status.

### 9.2 Model Comparison

Create a model comparison page.

Display:

- CVAE.
- Conditional GAN.
- Conditional WGAN-GP.
- U-Net Conditional Diffusion.
- Stable Diffusion-inspired Latent Diffusion.

Provide:

- Comparison tables.
- MSE/RMSE/MAE.
- R².
- Distributional metrics.
- Training time.
- Inference time.
- Downstream classification results.

Provide interactive charts to compare models.

Allow users to select individual features and compare their performance.

Clearly distinguish unavailable metrics from zero-valued metrics.

### 9.3 Interactive Prediction

Create a section where users can manually provide X features.

Generate the input interface dynamically from the X feature mapping.

Support:

- Numerical input fields.
- Categorical dropdowns.
- Binary inputs.

Provide a model selector.

When the user submits X:

1. Load the selected trained model.
2. Apply the saved X preprocessing pipeline.
3. Generate W.
4. Reverse the W preprocessing transformations.
5. Display the generated features.
6. Display sampling uncertainty where applicable.

Allow multiple models to generate W for the same X input.

Do not retrain models during normal inference.

If a model checkpoint is missing, show a clear message instead of silently training it.

### 9.4 Actual W vs Generated W

Create a dedicated comparison section.

Allow the user to select a test observation.

Display:

| Feature | Actual W | Generated W | Absolute Error |
|---|---:|---:|---:|

Support selecting the generative model.

Include:

- Actual versus generated feature values.
- Feature-wise errors.
- Scatter plots.
- Distribution plots.
- Error summary.

Also support comparing multiple models against the same actual W observation.

The actual W must come from the held-out test dataset.

Keep the corresponding X and W observations aligned.

Clearly indicate that manually entered X values do not have actual W unless the user supplies ground truth.

### 9.5 Sampling Interface

Where applicable, allow users to generate multiple W samples from the same X.

Display:

- Generated sample table.
- Mean generated W.
- Standard deviation.
- Feature-wise variation.
- Distribution visualizations.

This is particularly important for comparing probabilistic models.

---

## 10. Software Engineering Requirements

### Technology Stack

Use:

- Python 3.10 or compatible Python version.
- PyTorch.
- NumPy.
- Pandas.
- Scikit-learn.
- SciPy.
- Matplotlib.
- Seaborn.
- Plotly.
- Streamlit.
- Joblib.
- PyYAML.

Use additional dependencies only when justified.

### Environment Management

Use `uv` for dependency and environment management.

Do not use pip directly to manage project dependencies.

Initialize and maintain:

```bash
uv init
uv add torch torchvision torchaudio
uv add numpy pandas scipy scikit-learn
uv add matplotlib seaborn plotly
uv add streamlit joblib pyyaml
```

Add other dependencies when necessary.

Maintain:

- pyproject.toml
- uv.lock

Install and synchronize using:

```bash
uv sync
```

Execute scripts using:

```bash
uv run python -m src.data.feature_split
```

All project commands should work through `uv run`.

Do not introduce conflicting dependency versions.

Check PyTorch CUDA compatibility before installing GPU-specific builds.

### Code Quality

Follow:

- PEP 8.
- Type hints.
- Modular implementation.
- Meaningful function and variable names.
- Docstrings.
- Centralized configuration.
- Logging instead of excessive print statements.

Avoid unnecessary code duplication.

Separate model architectures, training, evaluation, and inference.

Do not hardcode file paths or hyperparameters throughout the codebase.

---

## 11. Command-Line Interface

Provide a straightforward workflow.

Expected commands:

### Prepare dataset

```bash
uv run python -m src.data.feature_split
```

### Train individual models

```bash
uv run python -m src.training.train_vae
uv run python -m src.training.train_gan
uv run python -m src.training.train_wgan
uv run python -m src.training.train_unet_diffusion
uv run python -m src.training.train_stable_diffusion
```

### Evaluate all models

```bash
uv run python -m src.evaluation.evaluate
```

### Launch dashboard

```bash
uv run streamlit run ui/app.py
```

Provide a configuration-driven option to train all models sequentially.

The workflow must not require manually editing Python files to change standard hyperparameters.

---

## 12. Testing

Create automated tests for:

1. Dataset loading.
2. Feature separation.
3. Preprocessing.
4. Train/test alignment.
5. Model forward passes.
6. Conditional generation.
7. Checkpoint saving/loading.
8. Inference.
9. Evaluation metrics.

At minimum, test that:

```python
generated_W = model.generate(X)

assert generated_W.shape[0] == X.shape[0]
assert generated_W.shape[1] == W_FEATURE_DIM
```

Ensure no NaN or infinite values are produced.

Test using small batches before full training.

---

## 13. README.md Requirements

Create a comprehensive README containing:

1. Project overview.
2. Research motivation.
3. Dataset source.
4. Dataset directory setup.
5. X and W feature definitions.
6. System architecture.
7. Generative models implemented.
8. Installation instructions.
9. Environment setup using uv.
10. Data preprocessing instructions.
11. Model training instructions.
12. Evaluation instructions.
13. Dashboard instructions.
14. Example prediction.
15. Evaluation metrics.
16. Project structure.
17. Hardware requirements.
18. Limitations.
19. Future research directions.

Include architecture diagrams using Mermaid where useful.

Do not claim experimental results before actually running experiments.

---

## 14. Important Research Constraints

The following requirements are mandatory.

### A. Avoid Data Leakage

- Do not use testing observations for model training.
- Do not fit preprocessing transformations on testing observations.
- Do not use attack labels as generator conditioning variables in the primary experiment.
- Do not use actual W during inference.
- Do not accidentally include W-derived information in X.

### B. Fair Comparison

All five models must:

- Use the same X/W split.
- Use the same training data.
- Use the same validation strategy.
- Be evaluated on the same test observations.
- Use comparable preprocessing.
- Have documented hyperparameters.

### C. Preserve Feature Types

Do not treat every feature as a continuous numerical variable.

Handle binary, categorical, and continuous features appropriately.

Generated binary values must be converted into valid binary values.

Generated categorical values must map to valid categories.

### D. Generative Quality vs Predictive Accuracy

A generative model is not necessarily a good model just because it achieves low MSE.

Investigate whether it preserves:

- Conditional feature distributions.
- Feature dependencies.
- Variability.
- Rare but important patterns.

A model that always predicts the conditional mean may have low MSE but fail to capture the actual distribution.

### E. Honest Research Reporting

Do not fabricate:

- Experimental results.
- Training performance.
- Model superiority.
- Statistical significance.
- Hardware utilization.

Document failed experiments and limitations.

---

## 15. Implementation Order

Implement the project in the following sequence.

**Phase 1: Dataset Understanding**

1. Inspect NSL-KDD99 folder.
2. Identify training and testing files.
3. Verify dataset schemas.
4. Finalize X/W feature grouping.
5. Generate descriptive statistics.
6. Create feature_mapping.json.

**Phase 2: Data Pipeline**

1. Implement loading.
2. Implement feature separation.
3. Implement preprocessing.
4. Save training/testing X and W.
5. Validate data integrity.

**Phase 3: Baselines**

1. Implement simple statistical baselines.
2. Implement multi-output MLP.
3. Implement Random Forest baseline.
4. Establish initial evaluation metrics.

**Phase 4: Generative Models**

Implement in this order:

1. Conditional VAE.
2. Conditional GAN.
3. Conditional WGAN-GP.
4. U-Net Conditional Diffusion.
5. Stable Diffusion-inspired Latent Diffusion.

Test each architecture independently before full training.

**Phase 5: Evaluation**

1. Implement reconstruction metrics.
2. Implement distributional metrics.
3. Implement sampling evaluation.
4. Implement downstream intrusion detection.
5. Generate comparison reports.

**Phase 6: UI**

1. Implement dashboard.
2. Implement model comparison.
3. Implement interactive prediction.
4. Implement actual versus generated W comparison.
5. Implement sampling visualization.

**Phase 7: Documentation and Validation**

1. Write README.md.
2. Test all commands.
3. Verify checkpoint loading.
4. Verify UI functionality.
5. Run end-to-end experiments.

---

## 16. Final Deliverables

The project is complete only when the following deliverables exist.

- [ ] Original NSL-KDD99 data preserved.
- [ ] X/W feature mapping documented.
- [ ] X_train and W_train generated.
- [ ] X_test and W_test generated.
- [ ] Preprocessing pipelines saved.
- [ ] Conditional VAE implemented and trained.
- [ ] Conditional GAN implemented and trained.
- [ ] Conditional WGAN-GP implemented and trained.
- [ ] U-Net Conditional Diffusion implemented and trained.
- [ ] Stable Diffusion-inspired Latent Diffusion implemented and trained.
- [ ] Baseline models implemented.
- [ ] Evaluation pipeline implemented.
- [ ] Model comparison results generated.
- [ ] Trained checkpoints saved.
- [ ] Interactive prediction implemented.
- [ ] Actual versus generated W comparison implemented.
- [ ] Sampling interface implemented.
- [ ] Streamlit dashboard functional.
- [ ] Automated tests implemented.
- [ ] pyproject.toml and uv.lock maintained.
- [ ] README.md completed.

## 17. Instructions to the Coding Agent

Act as a research-oriented machine learning engineer.

Before implementing anything:

1. Inspect the existing repository.
2. Inspect the NSL-KDD99 folder.
3. Understand the actual dataset schema.
4. Check the available Python environment and GPU.
5. Identify existing reusable code.

Do not overwrite existing files without inspecting them.

Do not create all files with placeholder implementations.

Implement working code incrementally.

After completing each phase:

- Run the relevant scripts.
- Check outputs.
- Fix errors.
- Update documentation.
- Record what was completed.

Prioritize correctness and reproducibility over architectural complexity.

Do not skip evaluation simply because training is successful.

If GPU memory or computational resources are limited, implement smaller configurations and document the limitations rather than silently skipping models.

**Final objective:** Build a complete experimental platform that compares five conditional generative architectures for reconstructing expensive network traffic features W from inexpensive features X, with reproducible experiments and an interactive interface for inspecting generated results.