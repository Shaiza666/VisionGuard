# Architecture

```mermaid
flowchart TD
    trainImg[Defect-free image] --> prep[Resize to 128 and normalize]
    prep --> backbone[Frozen ResNet-18 by default]
    backbone --> maps[layer2 and layer3]
    maps --> local[3x3 average pool and align]
    local --> reservoir[Capped patch reservoir]
    reservoir --> coreset[Greedy coreset]
    coreset --> bank[Nominal memory bank]
    testImg[Unseen image] --> prep2[Same preprocessing]
    prep2 --> backbone
    backbone --> query[Query patches]
    query --> nn[Chunked exact L2 search]
    bank --> nn
    nn --> imageScore[Image score]
    nn --> heatmap[Upsampled anomaly map]
```

## Modules

| Path | Role |
| --- | --- |
| `data/layout.py` | Finds MVTec files for all 15 categories. Does not open pixels and does not download data. |
| `data/visa.py` | Reads VisA `split_csv/1cls.csv` into the same sample records. |
| `data/splits.py` | Holds out a seeded fraction of good training paths. |
| `data/dataset.py` | Returns one training tensor or one test sample at a time. |
| `models/extractor.py` | Frozen ResNet-18 or WideResNet-50-2. `layer4` is not used. |
| `models/embedding.py` | Local pooling, alignment, and per-image patch sampling. |
| `models/memory.py` | Reservoir cap and greedy coreset. |
| `models/scoring.py` | Chunked nearest-neighbour distances and the image score. |
| `models/detector.py` | Extractor plus a loaded bank. |
| `training/memory_bank.py` | Streams the nominal split and writes the bank. |
| `inference/predict.py` | Loads a bank and checks that it matches the config. |
| `evaluation/` | AUROC, PRO, the validation threshold, and the CSV/JSON report. |
| `compare.py` | One row per backbone, coreset ratio, and category. |
| `visualization/heatmap.py` | Display overlay. |
| `app.py` | Streamlit inspection page. |
| `train.py`, `evaluate.py` | Command-line entry points. |

## What is intentionally absent

- No ViT or other transformer backbone.
- No Faiss index and no approximate search.
- No channel-reduction projection after the neighbourhood unfold used by the official code.
- No training loop over backbone weights.
- No 224×224 input in the default config.
- WideResNet-50-2 is optional. The default file does not select it.
- VisA is a separate CSV reader. Candle and pcb1 have ResNet-18 scores. The other ten categories were not run.

## Files written by a real run

The bottle and hazelnut measurement wrote these files locally. They stay gitignored because they depend on MVTec images that are not in the repository. The committed summary is `docs/results.md`. A few localization PNGs from that run are copied under `docs/figures/`.

- `reports/memory/<category>/memory_bank.npz`
- `reports/memory/<category>/metadata.json`
- `reports/evaluation/<category>.json`
- `reports/evaluation/<category>.csv`
- `reports/figures/<category>/`

If a bank is missing on a new machine, Inspect refuses to show a score. It does not fill one in. Rebuild with `train.py` after the category folders are present.
