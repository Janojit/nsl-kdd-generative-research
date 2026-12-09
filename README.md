# Class-conditional feature modelling on NSL-KDD

This project fits five models for **P(W | X, Y)**. Each model produces joint draws of 32 expensive features W given five inexpensive raw features X and a known binary outcome Y. Y is 0 for a normal connection and 1 for an attack. The benchmark measures calibration and joint fidelity against observed W held out from training.

A later acquisition study can use generated W to help decide where to measure actual W. Optimal sampling probabilities, selective measurement, and valid inference for the incremental predictive value of actual W are future work. Using W generated with known Y to predict that same Y would leak the target.

## Data and splits

| Role | Columns |
| --- | --- |
| X, in order | `duration`, `protocol_type`, `land`, `wrong_fragment`, `urgent` |
| W | The 32 recorded features from `hot` through `dst_host_srv_rerror_rate`, in source order. See `data/phase2/feature_mapping.json`. |
| Excluded | `service`, `flag`, `src_bytes`, `dst_bytes` |
| Metadata | Attack subtype, difficulty, source filename, 1-based row number, stable row ID, and duplicate-group ID |

The acquisition costs implied by X and W are research assumptions. The loader normalizes label whitespace and trailing periods, then checks the dataset label schema. The only conditioning inputs are prepared X and binary Y.

The pool contains 148,517 rows, with 125,973 from `KDDTrain+.txt` and 22,544 from `KDDTest+.txt`. The audit found 610 exact duplicate groups, all crossing the two original files. Under the retained (X,Y,W) schema, 10,162 groups contain duplicates, covering 38,051 rows, with 2,984 groups crossing the original files. The experiment keeps every row and assigns each complete retained-record group to one partition per repetition. Identical X alone can occur in every partition.

Within each binary class, a seeded permutation of groups is cut at the cumulative row count closest to the 20% test target. The same rule assigns 20% of the outer training pool to validation. Group sizes can shift these fractions and class proportions slightly. Configure seeds and fractions in `configs/data.yaml`.

| Split | Seed | Inner train | Validation | Test | Attack share in test | Test subtypes absent from inner train |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 01 | 42 | 95,050 | 23,763 | 29,704 | 48.118% | sqlattack |
| 02 | 123 | 95,050 | 23,762 | 29,705 | 48.116% | worm |
| 03 | 2026 | 95,086 | 23,774 | 29,657 | 48.194% | none |
| 04 | 3407 | 95,050 | 23,763 | 29,704 | 48.118% | none |
| 05 | 7777 | 95,052 | 23,764 | 29,701 | 48.113% | worm |

These are repeated stratified holdouts. Test rows can recur across repeats. The protocol measures generative performance on the pooled benchmark. Estimating generalization to unseen attack subtypes would require a dedicated split design.

~~~mermaid
flowchart LR
    A[Two full NSL-KDD files] --> B[Group equal retained X, Y, W]
    B --> C[Five seeded group-aware holdouts]
    C --> D[Fit preprocessor and models on inner train]
    D --> E[Choose checkpoints and diffusion sampler on validation]
    E --> F[Draw joint W on full test partitions given X and known Y]
    F --> G[Compare draws with recorded W]
~~~

### Transformations and domains

The conditioning vector C concatenates prepared X and Y. These splits produce eight conditioning columns, comprising scaled numerical X, the `land` bit, three protocol indicators, and Y. Unknown protocol strings yield an all-zero one-hot block. The inner training partition determines scalers, skew-based log-transform choices, protocol categories, constant detection, raw standard deviations, and positive-duration quartiles. Validation and test use those artifacts unchanged.

Binary probability heads use Bernoulli draws. Direct binary coordinates in U-Net diffusion use domain projection to {0,1}. Rates use [0,1] and two decimal places. Counts use nonnegative integers with an upper bound from inner training. `su_attempted` is ordered and takes values 0, 1, or 2. Projection audits out-of-range, off-grid, and train-constant deviations before enforcing the domains. Rounding allows point masses at zero and the schema records training zero proportions. `num_outbound_cmds` is degenerate in all five splits and has a fixed generated value of zero. Raw observed W is retained separately for comparison.

## Models and baselines

| Model | Conditioning and generation | Validation checkpoint objective |
| --- | --- | --- |
| CVAE | Encoder takes (C,W), decoder takes (C,prior z). Numeric and Bernoulli heads, with KL annealing. | Reconstruction MSE and BCE with fixed-weight KL |
| Conditional GAN | Generator takes (C,z). Discriminator receives (C,W) for both observed and generated W. Alternating updates, label smoothing and feature matching. | Two-draw energy score in model units |
| WGAN-GP | Generator takes (C,z). Critic takes (C,W). Gradient penalty interpolates W with C fixed. | Two-draw energy score in model units |
| U-Net diffusion | Residual tabular denoiser predicts noise from W at step t and C. | Noise-prediction MSE |
| Latent diffusion | A tabular autoencoder learns from inner-training W. A denoiser conditions on C in latent space. Sampling starts from latent noise and then decodes W. | Autoencoder reconstruction and latent noise-prediction MSE |

Diffusion benchmarks DDPM and configured deterministic DDIM step counts on a seeded validation subset. The fastest candidate within 5% of the best validation energy score is chosen and recorded. Latent diffusion starts from fresh tabular weights.

The empirical stochastic baseline samples complete inner-training W rows with replacement within Y. Mean, median, random forest, and multi-output MLP are point predictors. Mean and median summarize W in model space before inverse transformation. Random forest and MLP use the same C as the generators. Point-only models contribute to secondary tables.

## Evaluation

Each completed stochastic run generates at least 100 joint draws for every test row. Separate seeded streams govern generation, binary projection, rank ties, and rank jitter. Configuration and checkpoint hashes support reproduction. Chunk checkpoints and row summaries support resuming evaluation.

For each feature of each connection, L counts draws below the observation, and E counts exact ties. Rates are compared at recorded hundredth precision and discrete values after projection. The randomized rank R is uniform among L through L+E, and PIT is (R + U)/(M+1) with independent U uniform on [0,1). Diagnostics include histograms, empirical CDFs, and KS and Wasserstein-1 distances from theoretical uniformity. A U-shape can indicate insufficient spread, a center peak can indicate excess spread, and asymmetry can indicate bias. Randomized ties can make a constant feature look calibrated. Macro summaries use nonconstant features.

Central 90% intervals use linearly interpolated 5% and 95% empirical quantiles and inclusive boundaries. Reports include coverage, width, interval score and 50% and 80% coverage curves. The mean of the binary draws supplies event probabilities for Brier scores and reliability plots. Scalar CRPS uses the finite empirical ensemble, including the zero diagonal in the pair term. Energy score uses W scaled by inner-training standard deviations, excluding train constants. Its pair term uses 16 fixed, reproducibly sampled distinct-index pairs with replacement, multiplied by (M-1)/M. Normalized scalar and sharpness summaries use those same raw train scales.

Primary comparisons include overall, normal, attack, class-balanced, protocol, and duration strata. Duration uses a zero stratum and inner-training quartiles among positive values. Groups with fewer than 100 rows are flagged as sparse. With one observation per connection, uniform ranks can still coexist with misspecified conditional or joint distributions. Energy score and class-specific dependence comparisons complement marginal rank checks.

RMSE, MAE, MSE, and R² are secondary point measures. The generated point estimate is the per-row sample mean. Pooled and class-specific KS and Wasserstein distances, marginal CDFs, variances, and correlations describe secondary marginal fidelity. Undefined metrics remain missing. Aggregate tables record each split value, arithmetic mean, sample SD, and the number of defined split values. Paired differences use matching model/split/draw combinations. Repeated holdout summaries are descriptive because overlapping test sets create dependence.

## Reproduce

The unchanged `uv.lock` pins PyTorch 2.6 with CUDA 12.4. The verified environment is Windows, Python 3.10.11, PyTorch 2.6.0+cu124, and an NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GB VRAM. The CLI automatically detects the GPU. Training and model YAML files define the `lightweight` and `full` profiles.

~~~bash
uv sync --locked
uv run python -m src.data.feature_split --experiment phase2 --resume
uv run python -m src.training.train_all --experiment phase2 --pilot --resume
uv run python -m src.evaluation.evaluate --experiment phase2 --pilot --resume
uv run python -m src.training.train_all --experiment phase2 --splits all --models vae gan --epochs 12 --resume
uv run python -m src.evaluation.evaluate --experiment phase2 --splits all --models vae gan --num-samples 100 --resume
uv run python -m src.training.train_baselines --experiment phase2 --splits all --epochs 12 --device cpu --resume
uv run python -m src.training.train_all --experiment phase2 --splits all --models wgan unet_diffusion stable_diffusion --epochs 8 --batch-size 512 --autoencoder-epochs 8 --resume
uv run python -m src.evaluation.evaluate --experiment phase2 --splits all --num-samples 100 --resume
uv run streamlit run ui/app.py
uv run pytest -v
~~~

Individual training modules under `src.training` are `train_vae`, `train_gan`, `train_wgan`, `train_unet_diffusion`, `train_stable_diffusion`, and `train_baselines`. Use `--splits 1 2` or full IDs to select holdouts, `--models` to select models, and `--device` to override device detection. Training resume verifies completed artifacts and fits fresh models for incomplete runs. Evaluation resume reuses matching chunks. Use `--skip-aggregation` to defer writing aggregate tables and `--aggregate-only` to rebuild them. Pilot training uses a subset and shortened schedules. Pilot evaluation uses 128 test rows by default and writes separate artifacts.

In the managed Windows shell, the default uv cache was read-only. Setting `$env:UV_CACHE_DIR = "$PWD/.uv-cache"` placed downloads and locks in the workspace. Dependency installation then completed with the original lockfile.

~~~python
import pandas as pd

from src.inference.predict import load_trained_model, predict

x = pd.DataFrame([{
    "duration": 0,
    "protocol_type": "tcp",
    "land": 0,
    "wrong_fragment": 0,
    "urgent": 0,
}])
model = load_trained_model("vae", "split_01")
samples = predict(model, x, y=[0], seed=42)
assert samples.shape == (1, 100, 32)
~~~

## Artifacts and run status

- `data/phase2` contains the mapping, duplicate audit, split manifests, partition CSVs with row IDs, processed arrays, and fitted preprocessors.
- `models/phase2` contains model configurations, loss histories, checkpoint hashes, and best and final generative checkpoints.
- `experiments/phase2` contains evaluation manifests, projection audits, per-row summaries, calibration curves, pooled histograms, dependence comparisons, and static plots.
- `experiments/phase2/results` contains long-form metrics, per-split results, model/class comparisons, paired differences, and an `evaluation_summary.json` listing completed and pending runs.
- `models/phase2_pilot` and `experiments/phase2_pilot` contain isolated smoke-test outputs.

Phase 1 official-split files remain at their original paths under `data`, `models`, and `experiments`. The original inputs, checkpoints, generated-W classifier results, and metric tables are historical. The current CLI and UI read the Phase 2 namespace.

## Completed Phase 2 evaluations

All 25 generative fits and all 25 baseline fits were trained and evaluated. Each stochastic model generated 100 joint draws for each test row in each split, covering 148,471 held-out row occurrences across five overlapping test sets. The run audit verified all 50 manifests, checkpoint hashes, and exact held-out row IDs. It also checked the saved rank limits for the 30 stochastic model–split combinations.

The table gives overall means and sample standard deviations across five matched holdouts. PIT KS, normalized CRPS, and Brier are feature macros. Energy scores use the train-scaled joint vectors. The 90% interval coverage is a macro across nonconstant features.

| Stochastic model | Complete splits | Energy score | PIT KS | Normalized CRPS | Brier | 90% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CVAE | 5 | 2.535 ± 0.032 | 0.1893 ± 0.0186 | 0.2304 ± 0.0024 | 0.0192 ± 0.0005 | 0.890 ± 0.005 |
| Conditional GAN | 5 | 2.707 ± 0.063 | 0.1631 ± 0.0113 | 0.2527 ± 0.0052 | 0.0242 ± 0.0038 | 0.884 ± 0.017 |
| WGAN-GP | 5 | 6.409 ± 0.595 | 0.200 ± 0.006 | 0.300 ± 0.004 | 0.077 ± 0.003 | 0.930 ± 0.007 |
| U-Net diffusion | 5 | 60.046 ± 11.436 | 0.379 ± 0.014 | 3.139 ± 0.440 | 0.217 ± 0.064 | 0.997 ± 0.002 |
| Latent diffusion | 5 | 2.475 ± 0.068 | 0.135 ± 0.016 | 0.215 ± 0.008 | 0.019 ± 0.001 | 0.940 ± 0.005 |
| Empirical class-conditional sampler | 5 | 2.682 ± 0.040 | 0.0073 ± 0.0019 | 0.2358 ± 0.0026 | 0.0370 ± 0.0006 | 0.976 ± 0.001 |

Latent diffusion had the lowest mean energy score and normalized CRPS. The empirical sampler had the smallest overall PIT KS, with 97.6% coverage for its nominal 90% intervals. U-Net reached 99.7% coverage with extremely wide intervals, averaging 30.0 inner-training standard deviations in width compared with 0.88 for latent diffusion. Class and X-stratified diagnostics further localize these differences.

The runs used the lightweight architecture profile. CVAE, GAN, and point MLP had a budget of 12 epochs with batch size 256. WGAN-GP and both diffusion models had a budget of eight epochs with batch size 512. Each latent autoencoder had eight epochs. Both diffusion models used 100-step DDPM on every split after validation comparisons with 15- and 25-step DDIM. Latent diffusion used a larger inference batch of up to 32,768 vectors to reduce batch overhead. Each stochastic model used the same test rows and draw count.

| Model | Total fit minutes | Total evaluation minutes |
| --- | ---: | ---: |
| CVAE | 6.99 | 7.25 |
| Conditional GAN | 10.55 | 5.87 |
| WGAN-GP | 2.62 | 3.53 |
| U-Net diffusion | 2.62 | 20.83 |
| Latent diffusion | 2.92 | 8.35 |
| Empirical class-conditional sampler | 0.20 | 5.74 |
| Mean | 0.33 | 0.17 |
| Median | 0.28 | 0.19 |
| Random forest | 0.65 | 2.70 |
| MLP | 4.68 | 0.23 |

The totals sum to 31.8 fit minutes and 54.9 evaluation minutes. These are sums of per-job runtimes, including jobs that overlapped. The 23-test suite passed. A local Streamlit smoke test returned a healthy response, and repeated GPU inference with the same seeds reproduced the CVAE and latent diffusion draws.
