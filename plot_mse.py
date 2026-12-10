"""Plot held-out MSE per round from the last simulator run on the synthetic data."""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from make_signal_data import NOISE

workspace = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/nvflare/simulation/multiple-organizations")
sites = []
for site in ("site-1", "site-2"):
    log = (workspace / site / "log.txt").read_text()
    matches = re.findall(rf"{site}: evaluation=\S+ MSE=([\d.]+), baseline MSE=([\d.]+)", log)
    sites.append([(float(mse), float(baseline)) for mse, baseline in matches])

# The first evaluation is of the untrained model and the last repeats the best model.
mse = [(a[0] + b[0]) / 2 for a, b in zip(*sites)][1:-1]
baseline = (sites[0][0][1] + sites[1][0][1]) / 2

plt.figure(figsize=(6.4, 4.2))
plt.plot(range(1, len(mse) + 1), mse, label="CNN output")
plt.axhline(baseline, color="0.4", linestyle="--", linewidth=1, label="mean guess")
plt.axhline(NOISE ** 2, color="0.4", linestyle=":", linewidth=1.2, label="noise floor")
plt.xlim(0, len(mse))
plt.ylim(bottom=0)
plt.xlabel("federated round")
plt.ylabel("MSE")
plt.title("Model trained across two sites")
plt.legend(frameon=False)
plt.tight_layout()
output = Path(__file__).resolve().parent / "models" / "mse.png"
output.parent.mkdir(exist_ok=True)
plt.savefig(output, dpi=200)
print("Saved plot:", output)
