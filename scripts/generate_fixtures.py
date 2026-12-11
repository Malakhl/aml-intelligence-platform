"""Deterministic synthetic fixture generator for offline Phase 01+ tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from domain.contracts import PAYSIM_RAW_COLUMNS


def generate_paysim_fixture(target_dir: Path, seed: int = 42, num_rows: int = 240) -> Path:
    """Create a deterministic PaySim CSV fixture with positives across train/val/test steps."""
    rng = np.random.default_rng(seed)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "paysim_fixture.csv"

    tx_types = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    rows: list[dict[str, object]] = []
    # Spread cleanly across train (1..450 ~60%), val (451..590 ~20%), test (591..743 ~20%)
    n_train = max(1, int(round(num_rows * 0.6)))
    n_val = max(1, int(round(num_rows * 0.2)))
    n_test = max(1, num_rows - n_train - n_val)
    while n_train + n_val + n_test > num_rows:
        if n_train > n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_test -= 1

    steps = np.concatenate(
        [
            np.sort(rng.integers(2, 450, size=n_train)),
            np.sort(rng.integers(452, 590, size=n_val)),
            np.sort(rng.integers(592, 740, size=n_test)),
        ]
    )
    accounts_c = [f"C{1000 + i}" for i in range(25)]
    accounts_m = [f"M{5000 + i}" for i in range(10)]

    # Prior inbound seed transfer for fraud-linked accounts so pre-tx causal history carries real signal
    fraud_hubs = [accounts_c[1], accounts_c[2], accounts_c[6], accounts_c[7]]

    for i, step in enumerate(steps):
        tx_type = tx_types[i % len(tx_types)]
        is_fraud = 1 if (tx_type in {"TRANSFER", "CASH_OUT"} and (i % 10 in {1, 6} or i % 15 == 2)) else 0
        if is_fraud == 1:
            orig = fraud_hubs[i % len(fraud_hubs)]
            dest = accounts_c[(i + 9) % len(accounts_c)]
            if dest == orig:
                dest = accounts_c[(i + 10) % len(accounts_c)]
            amount = round(float(rng.uniform(45000.0, 260000.0)), 2)
            old_orig = round(amount * float(rng.uniform(0.9, 1.05)), 2)
            new_orig = 0.0
            old_dest = 0.0
            new_dest = 0.0 if (i % 2 == 0) else round(amount, 2)
        else:
            orig = accounts_c[i % len(accounts_c)]
            dest = accounts_m[i % len(accounts_m)] if tx_type == "PAYMENT" else accounts_c[(i + 3) % len(accounts_c)]
            amount = round(float(rng.uniform(50.0, 25000.0)), 2)
            old_orig = round(amount + float(rng.uniform(100.0, 5000.0)), 2)
            new_orig = round(old_orig - amount, 2) if tx_type != "CASH_IN" else round(old_orig + amount, 2)
            old_dest = round(float(rng.uniform(0.0, 10000.0)), 2) if dest.startswith("C") else 0.0
            new_dest = round(old_dest + amount, 2) if dest.startswith("C") else 0.0

        is_flagged = 1 if (tx_type == "TRANSFER" and amount > 200000.0) else 0
        rows.append(
            {
                "step": int(step),
                "type": tx_type,
                "amount": amount,
                "nameOrig": orig,
                "oldbalanceOrg": old_orig,
                "newbalanceOrig": new_orig,
                "nameDest": dest,
                "oldbalanceDest": old_dest,
                "newbalanceDest": new_dest,
                "isFraud": is_fraud,
                "isFlaggedFraud": is_flagged,
            }
        )

    df = pd.DataFrame(rows, columns=list(PAYSIM_RAW_COLUMNS))
    df.to_csv(out_path, index=False)
    return out_path


def generate_elliptic_fixture(target_dir: Path, seed: int = 42, num_nodes: int = 130) -> dict[str, Path]:
    """Create deterministic Elliptic CSV fixtures matching canonical 167-column schema."""
    rng = np.random.default_rng(seed)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Distribute nodes evenly across train (1..29), val (30..34), test (35..49)
    n_train = max(1, int(round(num_nodes * 0.45)))
    n_val = max(1, int(round(num_nodes * 0.25)))
    n_test = max(1, num_nodes - n_train - n_val)
    while n_train + n_val + n_test > num_nodes:
        if n_train > n_val and n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_test -= 1

    train_steps = [1, 5, 12, 20, 29]
    val_steps = [30, 32, 34]
    test_steps = [35, 40, 43, 47, 49]
    time_steps = [
        *[train_steps[i % len(train_steps)] for i in range(n_train)],
        *[val_steps[i % len(val_steps)] for i in range(n_val)],
        *[test_steps[i % len(test_steps)] for i in range(n_test)],
    ]
    tx_ids = [100000 + i for i in range(num_nodes)]

    # Assign classes preserving '1' (illicit), '2' (licit), and 'unknown' in every split
    classes: list[str] = []
    for i in range(num_nodes):
        if i % 6 == 0:
            classes.append("1")
        elif i % 3 == 1:
            classes.append("2")
        else:
            classes.append("unknown")

    # Build canonical 167-column matrix with mild class-correlated signal in feat_2..feat_4
    anon_features = rng.normal(0.0, 1.0, size=(num_nodes, 165))
    for i, cls in enumerate(classes):
        if cls == "1":
            anon_features[i, 0] += 1.6
            anon_features[i, 1] -= 1.2
        elif cls == "2":
            anon_features[i, 0] -= 0.6
            anon_features[i, 1] += 0.5
    anon_features = anon_features.round(6)
    features_df = pd.DataFrame(anon_features)
    features_df.insert(0, "time_step", time_steps)
    features_df.insert(0, "txId", tx_ids)

    features_path = target_dir / "elliptic_txs_features.csv"
    features_df.to_csv(features_path, header=False, index=False)

    classes_df = pd.DataFrame({"txId": tx_ids, "class": classes})
    classes_path = target_dir / "elliptic_txs_classes.csv"
    classes_df.to_csv(classes_path, index=False)

    # Build unique directed edges including both intra-timestep and cross-timestep causal dependencies
    edges: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    # Intra-step chains
    by_step: dict[int, list[int]] = {}
    for tid, ts in zip(tx_ids, time_steps):
        by_step.setdefault(ts, []).append(tid)
    for ts, tids in by_step.items():
        for a, b in zip(tids[:-1], tids[1:]):
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append((a, b))
    # Explicit valid cross-timestep edges (earlier timestep -> later timestep)
    for idx in range(0, len(tx_ids) - 1):
        src_ts = time_steps[idx]
        dst_ts = time_steps[idx + 1]
        if src_ts < dst_ts and (tx_ids[idx], tx_ids[idx + 1]) not in seen:
            seen.add((tx_ids[idx], tx_ids[idx + 1]))
            edges.append((tx_ids[idx], tx_ids[idx + 1]))

    edges_df = pd.DataFrame(edges, columns=["txId1", "txId2"])
    edgelist_path = target_dir / "elliptic_txs_edgelist.csv"
    edges_df.to_csv(edgelist_path, index=False)

    return {
        "features": features_path,
        "classes": classes_path,
        "edgelist": edgelist_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic fixtures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "fixtures",
        help="Destination directory for synthetic test fixtures.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ps_path = generate_paysim_fixture(args.output_dir / "paysim", seed=args.seed)
    el_paths = generate_elliptic_fixture(args.output_dir / "elliptic", seed=args.seed)
    print(f"Generated PaySim fixture: {ps_path}")
    print(f"Generated Elliptic fixtures: { {k: str(v) for k, v in el_paths.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
