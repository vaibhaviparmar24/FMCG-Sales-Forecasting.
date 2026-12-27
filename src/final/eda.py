"""EDA figures for the final thesis (from the processed panel; descriptive only)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.models import common as cm

O = cm.ROOT / "integration_final/figures"
O.mkdir(parents=True, exist_ok=True)


def main():
    p = pd.read_parquet(cm.ROOT / "data/processed/panel_store_category.parquet", columns=["store_id", "category_id", "week", "y", "zclass_label"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    w = p.groupby("week").y.sum(); ax[0].plot(w.index, w.values, color="#2e5c8a"); ax[0].axvline(125.5, ls="--", c="grey")
    ax[0].set_title("Weekly units, all series (observed)", fontsize=9); ax[0].set_xlabel("week (1 = 2023-02-26); dashed = train/test split")
    c = p.groupby("category_id").y.sum().sort_values(); ax[1].barh(c.index, c.values / 1e3, color="#2e5c8a"); ax[1].set_title("Units by category (thousands)", fontsize=9)
    z = p.groupby("week").apply(lambda d: (d.y == 0).sum() / d.y.notna().sum(), include_groups=False)
    ax[2].plot(z.index, z.values, color="#a33"); ax[2].set_title("Share of observed series-weeks with zero units", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(O / "eda_overview.png", dpi=140); plt.close(fig)
    s = p[p.week <= 125].groupby(["store_id", "category_id"]).y.mean()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].hist(s.values, bins=40, color="#2e5c8a"); ax[0].set_title("Mean weekly units per store x category series (weeks 1-125)", fontsize=9)
    zl = p[p.week <= 125].zclass_label.value_counts(); ax[1].barh(zl.index, zl.values, color="#2e5c8a"); ax[1].set_title("Zero / missing classification (weeks 1-125)", fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(O / "eda_series_distribution.png", dpi=140); plt.close(fig)
    print("ok", float(s.mean()), float(s.median()))


if __name__ == "__main__":
    main()
