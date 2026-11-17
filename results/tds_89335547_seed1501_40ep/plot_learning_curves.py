"""Recreate learning_curves.png from the exported TensorBoard scalars."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, ScalarFormatter

folder = Path(__file__).resolve().parent
with (folder / "training_scalars.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))
for row in rows:
    row.update(step=int(row["step"]), value=float(row["value"]),
               epoch=int(row["epoch"]) if row["epoch"] else 0)
rows = [row for row in rows if 1 <= row["epoch"] <= 40]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
for axis, tags, x_key, title, xlabel, ylabel in (
    (axes[0], ("train/loss", "val/loss"), "step", "CTC loss", "Optimizer step", "Loss (log scale)"),
    (axes[1], ("train/CER", "val/CER"), "epoch", "Character error rate", "Epoch", "CER % (log scale)"),
):
    for tag, color in zip(tags, ("#4876ad", "#d47736")):
        values = [row for row in rows if row["tag"] == tag]
        assert values, tag
        axis.plot([row[x_key] for row in values], [row["value"] for row in values],
                  label=tag, color=color, linewidth=1.5)
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel, yscale="log")
    axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis.yaxis.set_major_formatter(ScalarFormatter())
    axis.grid(alpha=0.2, which="both")
    axis.legend(frameon=False)
figure.savefig(folder / "learning_curves.png", dpi=180)
plt.close(figure)
print(folder / "learning_curves.png")
