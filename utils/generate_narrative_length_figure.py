"""Generate the source narrative-length histogram from the fixed processed CSV."""
import argparse
from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["retail_banking", "credit_reporting", "credit_card", "mortgages_and_loans", "debt_collection"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'figures')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # ── Figure 1: Character length histogram ───────────────────────────────────

    print("Generating char_length_histogram.png ...")

    RAW_CSV = ROOT / "dataset/complaints.csv"
    df_raw = pd.read_csv(RAW_CSV)
    df_raw = df_raw.dropna(subset=["narrative", "product"])
    df_raw = df_raw[df_raw["product"].isin(CATEGORIES)]
    df_raw["char_len"] = df_raw["narrative"].str.len()

    # Use full unfiltered dataset to show complete narrative length range
    # Clip at 1000 chars for display; anything beyond goes to the last bin
    MAX_DISPLAY = 1000
    df_raw["char_len_clipped"] = df_raw["narrative"].str.len().clip(upper=MAX_DISPLAY)

    # Three random seeds from the full dataset (N=5000 each) to show consistency
    rng = np.random.default_rng(0)
    idx_all = np.arange(len(df_raw))
    seed_lengths = {}
    for seed in [1, 2, 3]:
        rng_s = np.random.default_rng(seed)
        chosen = rng_s.choice(idx_all, size=min(5000, len(df_raw)), replace=False)
        seed_lengths[seed] = df_raw["char_len_clipped"].values[chosen]

    fig, ax = plt.subplots(figsize=(7, 3.5))

    colors = ["#1565C0", "#42A5F5", "#90CAF9"]
    bins = np.arange(0, MAX_DISPLAY + 25, 25)

    for (seed, lengths), color in zip(seed_lengths.items(), colors):
        ax.hist(lengths, bins=bins, alpha=0.55, color=color,
                label=f"Sample {seed}", edgecolor="white", linewidth=0.3)

    ax.axvline(x=250, color="red",     linestyle="--", linewidth=1.5, label="250-char limit")
    ax.axvline(x=500, color="darkred", linestyle="-",  linewidth=1.5, label="500-char limit")

    # shade excluded region
    ax.axvspan(500, MAX_DISPLAY, alpha=0.07, color="grey", label="Excluded (>500 chars)")

    ax.set_xlabel("Narrative Length (characters)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("CFPB Complaint Narrative Length Distribution", fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xlim(0, MAX_DISPLAY)
    ax.set_xticks(np.arange(0, MAX_DISPLAY + 1, 100))
    plt.tight_layout()
    out1 = os.path.join(args.output_dir, "char_length_histogram.png")
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {out1}")


if __name__ == '__main__':
    main()
