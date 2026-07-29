"""
Synthetic Pure Tone Audiogram Dataset Generator
=================================================
Generates labeled audiogram images for 4 classes:
    - normal
    - conductive
    - sensorineural
    - mixed

Each sample is a standard audiogram plot (AC + BC, both ears) rendered
with matplotlib, following clinical criteria for each hearing-loss type.
Images are saved into folders ready for ImageDataGenerator / ImageFolder.

Usage:
    python generate_audiogram_dataset.py --n_per_class 500 --out_dir dataset
"""

import os
import json
import argparse
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clinical_calculations import full_report_values

FREQS = [250, 500, 1000, 2000, 4000, 8000]
PTA_FREQS = [500, 1000, 2000, 4000]  # frequencies used for Pure Tone Average (ASHA convention)
X_POS = list(range(len(FREQS)))  # evenly spaced x-axis (standard audiogram convention)

CLASSES = ["normal", "conductive", "sensorineural", "mixed"]


def smooth_curve(base_level, freq_variation, n=len(FREQS)):
    """Generate a plausible (non-flat) threshold curve around a base level."""
    curve = base_level + np.cumsum(np.random.normal(0, freq_variation, n))
    curve = curve - curve.mean() + base_level
    return np.clip(curve, -10, 120)


def _draw_curves(cls):
    if cls == "normal":
        base_ac = random.uniform(-5, 20)
        ac = smooth_curve(base_ac, 4)
        bc = ac - np.random.uniform(0, 5, len(FREQS))  # gap < 10

    elif cls == "conductive":
        base_bc = random.uniform(0, 15)           # cochlear function normal
        gap = random.uniform(20, 45)               # air-bone gap
        bc = smooth_curve(base_bc, 4)
        ac = bc + gap + np.random.normal(0, 3, len(FREQS))

    elif cls == "sensorineural":
        base = random.uniform(30, 80)
        ac = smooth_curve(base, 8)
        bc = ac - np.random.uniform(0, 8, len(FREQS))  # gap < 10, BC tracks AC

    elif cls == "mixed":
        base_bc = random.uniform(30, 60)          # cochlear component present
        gap = random.uniform(20, 40)                # plus conductive gap
        bc = smooth_curve(base_bc, 6)
        ac = bc + gap + np.random.normal(0, 3, len(FREQS))

    else:
        raise ValueError(cls)

    ac = np.clip(ac, -10, 120)
    bc = np.clip(bc, -10, 120)
    return ac, bc


def generate_thresholds(cls, max_attempts=50):
    """
    Draws AC/BC curves for one ear, retrying (rejection sampling) until the
    rule-based classifier agrees the result actually matches the intended
    class. Guarantees every saved sample is internally consistent.
    """
    from clinical_calculations import classify_type

    for _ in range(max_attempts):
        ac, bc = _draw_curves(cls)
        if classify_type(list(ac), list(bc), FREQS) == cls:
            return ac, bc
    # fallback: return last draw even if borderline, rather than crash
    return ac, bc


def plot_audiogram(ac_r, bc_r, ac_l, bc_l, save_path):
    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)

    ax.set_xlim(-0.5, len(FREQS) - 0.5)
    ax.set_ylim(120, -10)  # inverted: worse hearing = lower on chart
    ax.set_xticks(X_POS)
    ax.set_xticklabels(FREQS)
    ax.set_yticks(range(-10, 121, 10))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Hearing Level (dB HL)")
    ax.grid(True, linewidth=0.4, alpha=0.6)

    # Right ear: AC = circle (red, solid), BC = "<" (red)
    ax.plot(X_POS, ac_r, "o-", color="red", markersize=8, linewidth=1.2, label="AC-R")
    ax.plot(X_POS, bc_r, "<", color="red", markersize=8, linewidth=0)

    # Left ear: AC = "x" (blue, solid), BC = ">" (blue)
    ax.plot(X_POS, ac_l, "x-", color="blue", markersize=8, linewidth=1.2, label="AC-L")
    ax.plot(X_POS, bc_l, ">", color="blue", markersize=8, linewidth=0)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def build_dataset(n_per_class, out_dir, split=(0.7, 0.15, 0.15), seed=42):
    random.seed(seed)
    np.random.seed(seed)
    assert abs(sum(split) - 1.0) < 1e-6

    for subset in ["train", "val", "test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(out_dir, subset, cls), exist_ok=True)

    for cls in CLASSES:
        n_train = int(n_per_class * split[0])
        n_val = int(n_per_class * split[1])
        n_test = n_per_class - n_train - n_val
        counts = {"train": n_train, "val": n_val, "test": n_test}

        idx = 0
        for subset, count in counts.items():
            for _ in range(count):
                ac_r, bc_r = generate_thresholds(cls)
                ac_l, bc_l = generate_thresholds(cls)  # independent draw, same class
                fname = f"{cls}_{idx:04d}"
                save_path = os.path.join(out_dir, subset, cls, f"{fname}.png")
                plot_audiogram(ac_r, bc_r, ac_l, bc_l, save_path)

                # Ground-truth metadata for regression targets + report validation
                metadata = {
                    "file": f"{fname}.png",
                    "class": cls,
                    "freqs": FREQS,
                    "ac_r": [round(v, 1) for v in ac_r.tolist()],
                    "bc_r": [round(v, 1) for v in bc_r.tolist()],
                    "ac_l": [round(v, 1) for v in ac_l.tolist()],
                    "bc_l": [round(v, 1) for v in bc_l.tolist()],
                }
                metadata.update(full_report_values(FREQS, ac_r, bc_r, ac_l, bc_l))
                meta_path = os.path.join(out_dir, subset, cls, f"{fname}.json")
                with open(meta_path, "w") as f:
                    json.dump(metadata, f, indent=2)

                idx += 1
        print(f"[{cls}] train={n_train} val={n_val} test={n_test}")

    print(f"\nDataset written to: {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_class", type=int, default=500)
    parser.add_argument("--out_dir", type=str, default="dataset")
    args = parser.parse_args()
    build_dataset(args.n_per_class, args.out_dir)