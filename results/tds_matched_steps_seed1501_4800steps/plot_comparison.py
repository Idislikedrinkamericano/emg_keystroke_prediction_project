"""Plot the TDS and BiLSTM results at the same optimizer update budget."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

folder = Path(__file__).resolve().parent
with (folder / "summary.csv").open(newline="") as file:
    results = list(csv.DictReader(file))
sessions = [int(row["train_sessions"]) for row in results]
assert sessions == [4, 8, 16]
assert all(int(row["optimizer_steps"]) == 4800 for row in results)

figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
for name, column, color, marker in (
    ("TDS", "tds_test_cer_percent", "#285a8d", "o"),
    ("BiLSTM", "bilstm_test_cer_percent", "#a34e25", "s"),
):
    axis.plot(sessions, [float(row[column]) for row in results],
              color=color, marker=marker, markersize=6, linewidth=2, label=name)
axis.set(
    title="Data efficiency at 4,800 optimizer updates",
    xlabel="Training sessions",
    ylabel="Held-out test CER",
    xticks=sessions,
)
axis.set_xticklabels([f'{n}\n({float(row["train_emg_minutes"]):.1f} min)'
                      for n, row in zip(sessions, results)])
axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
axis.spines[["top", "right"]].set_visible(False)
axis.grid(axis="y", alpha=0.25)
axis.legend(frameon=False)
figure.savefig(folder / "cer_vs_training_sessions.png", dpi=180)
