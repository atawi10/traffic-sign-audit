# Traffic Sign Visibility Audit

A reproducible audit of traffic-sign images that finds images that may need human review because they are dark, low-contrast, blurry or small. It uses Python, NumPy, pandas, Matplotlib and OpenCV only. No deep-learning model is trained.

**Case question:** Which images should be reviewed first, and what evidence supports that priority?

## Dataset

German Traffic Sign Recognition Benchmark (GTSRB), Real-Time Computer Vision Group, Ruhr-Universität Bochum.

- Official page: https://benchmark.ini.rub.de/gtsrb_dataset.html
- Archive record: https://zenodo.org/records/13741936

The dataset is **not** included in this repository. Only the labeled training images are used (`Train.csv` and the `Train/` folder).

### Where to put the data

Download the dataset and extract it so that the files look like this:

```
traffic-sign-audit/
└── data/
    ├── Train.csv
    ├── signnames.csv        (optional, gives sign names in the plots)
    └── Train/
        ├── 0/
        ├── 1/
        └── ...
```

`Test/`, `Test.csv`, `Meta/` and `Meta.csv` are not needed.

## Project structure

```
traffic-sign-audit/
├── README.md
├── requirements.txt
├── data/                 dataset goes here (not uploaded to GitHub)
├── notebooks/
│   └── traffic_sign_audit.ipynb
├── src/
│   └── audit.py          functions + TrafficSignAudit class
└── outputs/
    ├── figures/          saved Matplotlib figures
    └── processed/        saved tables (CSV)
```

## Installation

You need Python 3.10 or newer.

**Windows (Command Prompt or PowerShell)**

```
cd traffic-sign-audit
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**

```
cd traffic-sign-audit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

```
jupyter notebook notebooks/traffic_sign_audit.ipynb
```

Then choose **Kernel → Restart & Run All**. The notebook recreates all tables and figures from the raw annotations. Measuring the images takes a few minutes and a progress bar shows how far it is.

## Settings

All settings are in `src/audit.py`:

| Setting | Value | Meaning |
|---|---|---|
| `SELECTED_CLASSES` | 0, 2, 14, 17, 25, 27 | the six classes analysed |
| `SAMPLE_PER_CLASS` | 500 | max images per class for image measurements |
| `RANDOM_SEED` | 42 | makes the sample reproducible |
| `MAIN_CUTOFF` | 10 | main rule uses the 10th percentile |
| `SENSITIVITY_CUTOFFS` | 5, 10, 20 | main rule and two alternative settings |

The cutoffs are project triage settings. They are not official safety standards.

## Outputs

| File | Content |
|---|---|
| `outputs/processed/full_class_counts.csv` | image count per class from all annotation rows |
| `outputs/processed/image_features.csv` | tidy table, one row per processed image |
| `outputs/processed/image_flags.csv` | features with review flags and priority |
| `outputs/processed/class_summary.csv` | group-by summary per class |
| `outputs/processed/sensitivity_check.csv` | flag rate per class for P5 / P10 / P20 |
| `outputs/processed/roi_vs_full.csv` | ROI crop vs full image comparison |
| `outputs/processed/skipped_files.csv` | files that could not be processed and why |
| `outputs/figures/fig1 ... fig8` | the eight figures |
