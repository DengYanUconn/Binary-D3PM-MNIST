# Binary D3PM for Binarized MNIST

A STAT 5095 Statistical Generative Models course project implementing a binary specialization of Structured Denoising Diffusion Models (D3PM). The objective is to learn a generative distribution over 28 × 28 binary handwritten digit images using analytically defined forward corruption and a learned reverse process.

## Method

- MNIST: 60,000 training images, 10,000 held-out test images; threshold grayscale intensities at 0.5.
- Forward process: uniform binary transition kernel and cosine schedule. Sample noisy inputs directly using the cumulative transition probabilities.
- Reverse process: time-conditioned U-Net predicts clean-pixel logits; the forward kernel converts the predictions into Bernoulli reverse probabilities. Generate new binary digits by iterative reverse sampling.
- Training: variational KL loss plus auxiliary binary cross-entropy (BCE); exponential moving average (EMA) for evaluation and sampling.

## Configuration

| Parameter | Value |
|---|---:|
| Diffusion steps | 200 |
| Cosine offset | 0.008 |
| Maximum beta | 0.999 |
| Training epochs | 20 |
| Batch size | 128 |
| Learning rate | 0.0002 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Gradient clipping | 1.0 |
| EMA decay | 0.999 |
| Auxiliary BCE weight | 0.01 |
| Base channels | 32 |
| Random seed | 42 |

## Setup and running

### Google Colab (recommended)

1. Open `Binary_D3PM_MNIST.ipynb` in Colab.
2. Select **Runtime → Change runtime type → GPU**. The notebook automatically chooses CUDA if available; CPU execution is supported but full training and generation can be slow.
3. Run Sections 1–11 in order. MNIST is downloaded automatically into `./data` (internet access is required for the first download). The usual Colab environment has the dependencies; install missing packages from `requirements.txt` if needed.
4. Inspect Section 12 for the original reported results and discussion. Use the optional final export cell to download the newly generated run files and checkpoints.

### Local Jupyter

Use Python 3.10+ and a compatible PyTorch/Torchvision pair (for GPU builds see https://pytorch.org/get-started/locally/). From the repository root:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open the notebook and execute Sections 1–11 sequentially. If multiprocessing DataLoader workers cause problems on your platform, change `num_workers=2` to `num_workers=0` in Section 1. The default output directory is `./runs_e20_t200_b128/`; running training again overwrites matching checkpoint/output names, so back up a previous run first. The seed is set, but exact reproducibility across hardware and library versions is not guaranteed.

### Evaluating an existing compatible checkpoint

Run Sections 1–8 to define the classes and initialize paths, put `binary_d3pm_last.pt` from the matching run in `runs_e20_t200_b128/`, skip Section 9, and run Sections 10–11. Only load trusted checkpoints. The checkpoint restores EMA weights and the diffusion configuration; older checkpoints lack explicit schedule fields and use the original defaults. No pretrained weights are distributed here.

## Main results (original course presentation)

| Metric | Reported value |
|---|---:|
| Combined training loss (epoch 1 → 20) | 0.002426 → 0.001652 (−31.9%) |
| Variational loss (epoch 20) | 0.000415 |
| Auxiliary BCE (epoch 20, unweighted) | 0.123674 |
| Held-out negative ELBO | 0.11787 bits/dim |
| Pixel accuracy / foreground F1 at t=100 | 96.33% / 86.23% |
| Pixel accuracy / foreground F1 at t=200 | 86.76% / 19.07% |
| All-zero baseline | 86.58% |
| Mean sampling time | 0.909 s/image (Tesla T4, batch size 1) |
| U-Net evaluations per image | 200 |

The negative ELBO is a Monte Carlo estimate of a variational upper bound on NLL (four repeats). The sampling benchmark uses one warm-up and three timed batches. These are historical reported values, not a fresh rerun. Timings, loss estimates and generated samples may differ between runs.

### Generated samples

![64 generated binary MNIST samples reported at epoch 20](reported_results/generated_digits.png)

### Training performance

![Reported loss curves; auxiliary BCE weighted by 0.01](reported_results/training_loss.png)

### Denoising performance

![Reported denoising curves and baselines](reported_results/denoising_performance.png)

The model learns useful denoising behavior at low and moderate noise. At high noise, clean-image reconstruction is uncertain: overall pixel accuracy can remain high due to background imbalance, while foreground F1 falls. This does not directly measure unconditional generation quality. Many generated digits are recognizable, but some remain ambiguous. No external generative baseline or ablation study was reported.

## Output files

Sections 9–11 create the following in `runs_e20_t200_b128/`:

- `binary_d3pm_last.pt` and periodic epoch checkpoints
- `training_history.json` and `training_loss_curves.png`
- `samples_epoch_*.png`
- `final_results/generated_digits.png` and `reverse_diffusion_trajectory.png`
- `final_results/denoising_metrics.csv`, `denoising_performance.png`, and `final_evaluation_metrics.json`

`reported_results/` contains figures from the original presentation, kept separate from new experiment outputs. Raw historical JSON/CSV and weights are not included. See notebook Sections 12–13 for discussion and references.

## Verification

The notebook passed format and syntax validation and a synthetic-image CPU smoke test, including 200-step reverse sampling and checkpoint round-trip. See [verification.md](verification.md). Full 20-epoch MNIST training and held-out evaluation were not rerun for this package.

## References and implementation

- Austin et al. (2021), [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006), NeurIPS.
- Nichol & Dhariwal (2021), [Improved Denoising Diffusion Probabilistic Models](https://proceedings.mlr.press/v139/nichol21a.html), ICML.
- [Torchvision MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) and [PyTorch](https://docs.pytorch.org/docs/stable/).

The implementation specializes the discrete diffusion method to binary pixels, with a uniform kernel, Bernoulli posterior, time-conditioned U-Net and hybrid loss. It includes numerical checks, training, generation, and evaluation. The final notebook makes schedule configuration explicit and saves it in new checkpoints, preserving the original default model. The export cell also supports local Jupyter.

### AI assistance

OpenAI [ChatGPT](https://chatgpt.com/) was used as an AI-assisted development tool throughout this project, including explanations of the mathematical framework, Python code generation and refinement, debugging, interpretation of experimental results, and preparation of the notebook, presentation, and project documentation. The implementation choices, training configuration, reported numerical results, and limitations are documented in the notebook and README.
