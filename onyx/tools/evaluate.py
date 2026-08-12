#!/usr/bin/env python
"""
Onyx evaluator (protected). Loads the fixed benchmark, runs the editable
solver.solve.identify() in a subprocess with a timeout, scores the returned
atoms against the noiseless held-out window, and emits exactly one
`METRIC score=<value>` line.

score = order + LAMBDA * NMSE   (minimize)

  order: number of returned atoms with |coeff| > PRUNE_EPS
  NMSE:  ||Re(h_hat) - h_true||^2 / ||h_true||^2 on the held-out window,
         computed with the ground truth the solver never saw
  LAMBDA: fixed trade-off constant, see onyx/onyx.md for rationale

Anti-gaming constraints (violations => score = PENALTY):
  - every returned pole must satisfy |pole| < 1 (open unit disk / stability)
  - at most MAX_ATOMS returned atoms
  - solver must return within SOLVE_TIMEOUT_SECONDS
"""
import json
import multiprocessing as mp
import os
import sys

LAMBDA = 8.0
PRUNE_EPS = 1e-6
MAX_ATOMS = 20
SOLVE_TIMEOUT_SECONDS = 90
PENALTY = 1.0e6

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _worker(train_t, train_y, conn):
    try:
        sys.path.insert(0, REPO_ROOT)
        from solver.solve import identify
        atoms = identify(train_t, train_y)
        serializable = [(complex(p).real, complex(p).imag,
                          complex(c).real, complex(c).imag) for p, c in atoms]
        conn.send(("ok", serializable))
    except Exception as exc:  # noqa: BLE001
        conn.send(("error", repr(exc)))
    finally:
        conn.close()


def run_solver(train_t, train_y):
    parent_conn, child_conn = mp.Pipe()
    proc = mp.Process(target=_worker, args=(train_t, train_y, child_conn))
    proc.start()
    proc.join(SOLVE_TIMEOUT_SECONDS)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return None, "timeout"
    if parent_conn.poll():
        status, payload = parent_conn.recv()
        if status == "ok":
            return payload, None
        return None, payload
    return None, "no result returned"


def main():
    with open(os.path.join(REPO_ROOT, "benchmark", "data.json")) as f:
        data = json.load(f)

    atoms_raw, err = run_solver(data["train_t"], data["train_y"])
    if err is not None:
        print(f"solver failed: {err}", file=sys.stderr)
        print(f"METRIC score={PENALTY}")
        return

    atoms = [(complex(pr, pi), complex(cr, ci)) for pr, pi, cr, ci in atoms_raw]
    atoms = [(p, c) for p, c in atoms if abs(c) > PRUNE_EPS]

    if len(atoms) == 0:
        print("no atoms returned", file=sys.stderr)
        print(f"METRIC score={PENALTY}")
        return

    if len(atoms) > MAX_ATOMS:
        print(f"too many atoms: {len(atoms)} > {MAX_ATOMS}", file=sys.stderr)
        print(f"METRIC score={PENALTY}")
        return

    for p, _ in atoms:
        if abs(p) >= 1.0:
            print(f"unstable pole outside open unit disk: |{p}|={abs(p)}", file=sys.stderr)
            print(f"METRIC score={PENALTY}")
            return

    holdout_t = data["holdout_t"]
    holdout_h_true = data["holdout_h_true"]

    h_hat = []
    for t in holdout_t:
        val = sum(c * (p ** t) for p, c in atoms)
        h_hat.append(val.real)

    num = sum((hh - ht) ** 2 for hh, ht in zip(h_hat, holdout_h_true))
    den = sum(ht ** 2 for ht in holdout_h_true) + 1e-12
    nmse = num / den

    order = len(atoms)
    score = order + LAMBDA * nmse

    print(f"order={order} nmse={nmse:.6f} true_order={data['true_order']}", file=sys.stderr)
    print(f"METRIC score={score}")


if __name__ == "__main__":
    main()
