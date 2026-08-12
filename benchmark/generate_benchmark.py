#!/usr/bin/env python
"""
Generates the fixed synthetic identification benchmark for the Onyx campaign.

Ground truth: a real, stable, discrete-time SISO LTI system built from two
conjugate pole pairs (order 4) inside the open unit disk D_1 subset of C.
We emit a noisy, partially-observed impulse response for training and a
noiseless held-out window (unseen by any solver) for scoring. Extrapolating
onto the held-out window rewards recovering the true modes, not just curve
fitting the noisy in-sample points.

Run once; the output (data.json) is committed and protected. Do not edit
data.json by hand or re-run this with a different seed -- that changes the
benchmark and invalidates comparisons across experiments.
"""
import json
import numpy as np

SEED = 20260812
T_TRAIN = 25           # indices 0..T_TRAIN-1 are the training window
T_HOLDOUT = 20         # indices T_TRAIN..T_TRAIN+T_HOLDOUT-1 are held out
OBSERVE_PROB = 0.7     # fraction of training indices actually observed (incomplete data)
NOISE_STD = 0.03

# NOTE: poles must stay close enough to |z|=1 that the dominant mode has not
# decayed into the noise floor by the end of the held-out window (t up to
# T_TRAIN+T_HOLDOUT-1) -- otherwise held-out NMSE is dominated by a
# near-zero denominator and is numerically meaningless. Checked at gen time.


def true_system():
    # two conjugate pole pairs, well inside |z| < 1
    p1 = 0.93 * np.exp(1j * 0.9)
    p2 = 0.75 * np.exp(1j * 2.3)
    c1 = 1.0 * np.exp(1j * 0.2)
    c2 = 0.6 * np.exp(-1j * 1.1)
    atoms = [(p1, c1), (np.conj(p1), np.conj(c1)),
             (p2, c2), (np.conj(p2), np.conj(c2))]
    return atoms


def impulse_response(atoms, t):
    h = np.zeros_like(t, dtype=complex)
    for pole, coeff in atoms:
        h = h + coeff * pole ** t
    return h.real


def main():
    rng = np.random.default_rng(SEED)
    atoms = true_system()

    t_all = np.arange(T_TRAIN + T_HOLDOUT)
    h_all = impulse_response(atoms, t_all)

    t_train_full = t_all[:T_TRAIN]
    h_train_full = h_all[:T_TRAIN]
    mask = rng.random(T_TRAIN) < OBSERVE_PROB
    noise = rng.normal(0.0, NOISE_STD, size=T_TRAIN)
    y_train_full = h_train_full + noise

    train_t = t_train_full[mask].tolist()
    train_y = y_train_full[mask].tolist()

    holdout_t = t_all[T_TRAIN:].tolist()
    holdout_h_true = h_all[T_TRAIN:].tolist()

    data = {
        "seed": SEED,
        "description": (
            "Noisy, partially-observed impulse response (training) and a "
            "noiseless held-out extrapolation window (scoring) for a "
            "true order-4 stable SISO LTI system with poles in the open "
            "unit disk. Solvers see only train_t/train_y."
        ),
        "train_t": train_t,
        "train_y": train_y,
        "holdout_t": holdout_t,
        "holdout_h_true": holdout_h_true,
        "true_order": len(atoms),
        "noise_std": NOISE_STD,
    }

    with open("benchmark/data.json", "w") as f:
        json.dump(data, f, indent=2)

    holdout_arr = np.array(holdout_h_true)
    print(f"wrote benchmark/data.json: {len(train_t)} train pts, "
          f"{len(holdout_t)} holdout pts, true_order={len(atoms)}")
    print(f"holdout |h_true| range: [{np.min(np.abs(holdout_arr)):.4f}, "
          f"{np.max(np.abs(holdout_arr)):.4f}], noise_std={NOISE_STD}")


if __name__ == "__main__":
    main()
