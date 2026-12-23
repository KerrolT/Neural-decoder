# Neural Decoding

Decoding hand movement from motor cortical population activity, the core
problem behind motor brain-computer interfaces (BCIs).

Given spike counts from an array of neurons, predict the velocity of the hand
in each time bin, using only activity up to that moment. The question behind
the project: **does a deep model actually earn its complexity over a simple
linear one?**

## Status

The project is being rebuilt from scratch in small phases. The earlier version
is on the [`main`](../../tree/main) branch.

**First result, on simulated data:** ridge regression decodes hand velocity with
R² = 0.930 on 40 held-out reaches (95% interval 0.921 to 0.934, from resampling
those reaches). This simulation is easy: it has only 8 different movements, so
every test movement also appears in training. Phase 4 makes it harder.

- [x] **1. One neuron:** one reach, one cosine-tuned neuron
- [x] **2a. Population:** 96 neurons over 200 reaches to 8 targets
- [x] **2b. Dataset:** velocity targets, trial split, causal windows
- [x] **3. First decoder:** ridge regression, scored on held-out reaches
- [ ] **4. Harder data and a Kalman filter:** neural lead times, shared noise
- [ ] **5. GRU:** a small recurrent network in PyTorch
- [ ] **6. Tuning recovery:** did the network learn the true tuning?
- [ ] **7. Real recordings:** MC_Maze from [DANDI 000128](https://dandiarchive.org/dandiset/000128)
- [ ] **8. Benchmark:** every decoder on the real data
- [ ] **9. Live decoder service:** a local API that decodes spikes as they arrive
- [ ] **10. Write-up**

## The simulated data

Each neuron follows the cosine-tuning model of Georgopoulos et al. (1982): it
fires most when the hand moves in its preferred direction and least when the
hand moves the opposite way. Hand speed follows a smooth minimum-jerk curve,
and spike counts are Poisson.

Starting with simulated data means the right answer is known, so a bug in the
pipeline shows up as a bug instead of looking like a weak model.

## Two rules for honest scores

Both are covered by tests.

- **Split by trial, never by bin.** Neighbouring bins in a reach are nearly
  identical. Putting one in training and the next in test leaks the answer. For
  ridge on the current simulation the leak is small, about 0.003 R².
- **Use only the past.** To predict velocity in a bin, the decoder sees spikes
  from that bin and the nine before it (200 ms in total). A real-time BCI
  cannot see future spikes.

## Run it

```bash
uv venv --python 3.12
uv pip install numpy matplotlib pytest

.venv/bin/python scripts/one_neuron.py   # phase 1
.venv/bin/python scripts/population.py   # phase 2a
.venv/bin/python scripts/dataset.py      # phase 2b
.venv/bin/python scripts/ridge.py        # phase 3, about a minute
.venv/bin/python -m pytest
```

Figures are saved in `results/`.

## Reference

Georgopoulos et al. (1982), *Journal of Neuroscience*: directional tuning in
motor cortex.
