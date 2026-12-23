# Changelog

All notable changes to `cub200-bird-detection-pytorch` are documented here.

## [0.1.0] - 2026-12-23 (P3-A Pre-Release Staging)
- Confirmed zero references and removed obsolete `02xvnlianhuizong.py`; retained final 3-stage pipeline (`00xvnlianceshi.py`, `01xvnlian.py`, `02predict.py`).
- Excluded all unlicensed CUB-200 / Flickr bird-photo collages (`figure_01/03/04`) in addition to the raw dataset and 30 `single_predictions/` images.
- Added pure-data Matplotlib chart `final_results/paper_figures/figure_03_validation_metrics.png` generated directly from `validation_metrics_clean.csv`.
- Upgraded `requirements.txt` with baseline minimum versions and finalized `README.md` with Mermaid pipeline diagram, top-20 subset scope, non-COCO-mAP disclaimer, and Caltech dataset citation.
- `LICENSE` intentionally withheld pending author confirmation.
