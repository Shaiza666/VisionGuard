# Local datasets

Put MVTec AD here, not inside the `data/` Python package. A folder named `data/mvtec` would shadow the import path.

```text
datasets/mvtec/bottle/...
datasets/mvtec/hazelnut/...
datasets/visa/split_csv/1cls.csv
datasets/visa/candle/...
```

The directory is gitignored. Download and license steps are in `docs/dataset_instructions.md`. Nothing in this folder is fetched by the code. Every MVTec category uses the same layout as bottle. VisA stays in its own tree and is read from the CSV.

The 22 November 2026 measurement placed all 15 MVTec categories here from <https://huggingface.co/datasets/foersben/mvtec-ad>, and VisA candle and pcb1 from the AWS archive named in `docs/dataset_instructions.md`. The images were not committed. Scores are in `docs/results.md`. The earlier bottle 0.9929 and hazelnut 0.9907 figures used the full training split. Repeat that protocol only with `evaluation.validation_ratio: 0` and `evaluation.threshold_policy: oracle_f1_on_test`.
