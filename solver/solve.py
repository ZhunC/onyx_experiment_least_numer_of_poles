"""
Editable solver. Implement `identify(train_t, train_y)`.

Given partial, noisy samples of a real impulse response, return a sparse
set of atoms (pole, coeff) with pole in the OPEN unit disk (|pole| < 1)
such that Re(sum_j coeff_j * pole_j**t) reconstructs the signal well on
UNSEEN future indices, using as few atoms as possible.

Return format: list of (complex pole, complex coeff) tuples. Real poles
are allowed (coeff real). Complex poles should normally appear as
conjugate pairs so the reconstruction is real, but this is not enforced --
only |pole| < 1 is enforced (violations invalidate the whole submission).

This baseline is a naive epsilon-net atomic-norm-style approach (grid over
the disk + manual ISTA for an L1-penalized fit + hard thresholding), in the
spirit of the atomic norm papers in ../ (Bekiroglu/Yilmaz/Lagoa/Sznaier).
It is intentionally unrefined -- improve the candidate grid, the sparse
solver, or replace the whole strategy (e.g. SVM-dual support-atom
formulation, number-theoretic candidate point sets, greedy/OMP-style
combinatorial search).
"""
import numpy as np

PRUNE_EPS = 1e-6


def _candidate_dictionary():
    radii = [0.3, 0.5, 0.7, 0.85, 0.95]
    angles = np.linspace(0, np.pi, 9)  # 0..pi; negative angles added via conjugates
    poles = []
    for r in radii:
        for a in angles:
            p = r * np.exp(1j * a)
            poles.append(p)
            if abs(p.imag) > 1e-9:
                poles.append(np.conj(p))
    return np.array(sorted(set(poles), key=lambda z: (z.real, z.imag)))


def _ista_complex(Phi, y, lam, n_iter=300):
    # minimize ||Phi c - y||_2^2 + lam * ||c||_1 over complex c, real y
    n = Phi.shape[1]
    c = np.zeros(n, dtype=complex)
    L = np.linalg.norm(Phi, 2) ** 2 + 1e-9
    step = 1.0 / L
    for _ in range(n_iter):
        resid = Phi @ c - y
        grad = Phi.conj().T @ resid
        c = c - step * grad
        mag = np.abs(c)
        shrink = np.maximum(mag - lam * step, 0.0)
        c = np.where(mag > 0, c * (shrink / np.maximum(mag, 1e-15)), 0.0)
    return c


def identify(train_t, train_y):
    t = np.array(train_t, dtype=float)
    y = np.array(train_y, dtype=float)

    poles = _candidate_dictionary()
    Phi = np.array([[p ** ti for p in poles] for ti in t])  # (n_samples, n_atoms)

    c = _ista_complex(Phi, y, lam=0.4)

    candidates = [(p, coeff) for p, coeff in zip(poles, c)
                  if abs(coeff) > PRUNE_EPS and abs(p) < 1.0]
    candidates.sort(key=lambda pc: abs(pc[1]), reverse=True)
    top = candidates[:8]
    return [(complex(p), complex(coeff)) for p, coeff in top]


if __name__ == "__main__":
    import json
    with open("benchmark/data.json") as f:
        data = json.load(f)
    result = identify(data["train_t"], data["train_y"])
    print(f"found {len(result)} atoms")
    for p, c in result:
        print(f"  pole={p:.4f} |pole|={abs(p):.4f} coeff={c:.4f}")
