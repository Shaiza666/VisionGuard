# Reports

Detection numbers are produced only by `evaluate.py` and `compare.py`. The committed copy of the 22 November 2026 run is `results/`. Memory banks, local evaluation dumps, figure dumps, logs, and `comparisons/` stay gitignored. The narrative is `docs/results.md` and `docs/research_report.md`. The short statement is `docs/abstract.md`.

Published scores from Roth et al., CVPR 2022, are not copied here.

Generated files:

- `memory/<category>/` — nominal patch bank and metadata. `metrics` in the metadata stays null. The bank is not a score report.
- `evaluation/<category>.json` — measurements from that run, including PRO, the threshold source, timings, and the config.
- `evaluation/<category>.csv` — one flat row of the same measurement.
- `comparisons/results.csv` and `comparisons/results.json` — output of `compare.py`. These stay gitignored.
- `results/` — the committed 22 November 2026 tables: per category, both backbones, the oracle comparison, the coreset ablation, VisA candle and pcb1, and `summary.json`.
- `figures/<category>/` — display overlays. Colors are min-max scaled per image. A few of those PNGs are copied into `docs/figures/` for the write-up.

Those generated paths are gitignored.
