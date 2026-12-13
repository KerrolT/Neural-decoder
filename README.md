# Neural Decoding

Decoding intended hand movement from motor cortical population activity —
the core problem behind motor brain-computer interfaces.

Given binned spike counts from an electrode array in motor cortex, predict
the velocity of the hand, bin by bin, using only activity from the past.
This project compares four decoders on the same data, from a closed-form
linear filter to a small transformer, and asks a question that is easy to
skip: **does the deep model actually earn its complexity?**

## Result so far

On synthetic data with known ground truth (500 trials, 96 channels, 20 ms bins):

| model      | test R² | corr  | fit time |
|------------|---------|-------|----------|
| GRU        | 0.950   | 0.975 | 19.8 s   |
| Transformer| 0.941   | 0.970 | 22.7 s   |
| Wiener     | 0.938   | 0.969 | 0.2 s    |
| Kalman     | 0.861   | 0.932 | 0.3 s    |

The GRU wins, but by 0.012 R² over a ridge regression that fits a hundred
times faster. That is the expected and honest result: this synthetic data is
*generated* by a linear cosine-tuning model, so a linear decoder is close to
optimal by construction. The gap is a measure of how much the networks
exploit the noise correlations and firing-rate nonlinearity, and not much
more.

Which is exactly why the synthetic generator exists — it validates the
pipeline and calibrates expectations before real recordings, where cortical
responses are genuinely nonlinear and the ranking should change.

## Why synthetic data first

The generator in `data/synthetic.py` implements the classic Georgopoulos
cosine-tuning model: a motor cortical neuron's firing rate varies with the
*direction* of hand movement, as a cosine of the angle to its preferred
direction. Reaches follow a minimum-jerk profile, which is how human
point-to-point movement actually looks. Each neuron leads the movement by
50–150 ms, and a shared gain fluctuation couples the population, because
independent Poisson units are much easier to decode than real ones.

Because the ground-truth mapping is known, a broken pipeline is obvious: a
linear decoder *must* score well. A silent off-by-one in the windowing code
would otherwise look like a modelling problem for days.

## Two things that quietly ruin results

Both are enforced in code and covered by tests:

**Split by trial, never by bin.** Adjacent bins within a trial are strongly
correlated. A random split over bins puts bin 20 in training and bin 21 in
test, leaks the answer, and inflates R² dramatically. Every split here is
over whole trials.

**Keep the window causal.** A decoder predicting velocity at bin *t* may use
spikes from bins *t−k+1 … t*, and nothing later. Any peek into the future
makes the result meaningless for a real-time BCI. `test_windows_are_causal`
checks the window contents directly rather than trusting the shapes.

## Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# NVIDIA or CPU
uv pip install torch

# AMD (7900 XT / gfx1100)
uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
```

On a ROCm build, an AMD card reports through the CUDA API, so
`torch.cuda.is_available()` is `True` and `device="cuda"` is correct for a
Radeon GPU. `device.describe()` prints the hardware actually selected, so a
silent fall back to CPU does not go unnoticed mid-run.

## Usage

```bash
# Baselines only — no PyTorch needed, runs in about a second
python scripts/benchmark.py

# Everything
python scripts/benchmark.py --models all

# Bigger session on the GPU
python scripts/benchmark.py --models all --trials 2000 --epochs 100 --device cuda

pytest
```

## Layout

```
src/neural_decoding/
├── data/
│   ├── synthetic.py    cosine-tuned centre-out reach generator
│   └── prepare.py      trial splits, normalisation, causal windows
├── models/
│   ├── baselines.py    Wiener filter, Kalman filter (NumPy only)
│   └── recurrent.py    GRU, transformer encoder (PyTorch)
├── metrics.py          R², correlation, RMSE per dimension
├── device.py           device selection, ROCm-aware
└── train.py            training loop, early stopping on val R²
scripts/benchmark.py    runs every decoder, prints the table
tests/test_pipeline.py  19 tests, leakage and causality included
```

The NumPy baselines import without PyTorch installed, so the comparison
still runs on a machine with no GPU stack.

## Next

- [ ] Real recordings via the [Neural Latents Benchmark](https://neurallatents.github.io/)
      (MC_Maze) and [DANDI](https://dandiarchive.org/) — `data/nlb.py`
- [ ] Latent dynamics: how few dimensions still support a good decode?
- [ ] Cross-session transfer, the thing that actually blocks clinical BCIs
- [ ] Per-neuron ablation against ground-truth tuning, as a sanity check on
      what the networks learned

## References

- Georgopoulos et al. (1982), *Journal of Neuroscience* — directional tuning
- Wu et al. (2006), *Neural Computation* — Kalman filtering for neural decoding
- Pandarinath et al. (2018), *Nature Methods* — LFADS and latent dynamics
- Churchland et al. (2012), *Nature* — rotational dynamics in motor cortex
