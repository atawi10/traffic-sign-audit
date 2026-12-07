"""
Traffic Sign Visibility Audit - helper functions and the TrafficSignAudit class.

Dataset: German Traffic Sign Recognition Benchmark (GTSRB), training images.
All paths are relative to the project folder (no personal computer paths).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


# ------------------------------------------------------------------
# Settings (project choices, not official standards)
# ------------------------------------------------------------------
SELECTED_CLASSES = [0, 2, 14, 17, 25, 27]   # 6 classes with different sizes
SAMPLE_PER_CLASS = 500                      # max images per class for image metrics
RANDOM_SEED = 42
MAIN_CUTOFF = 10                            # main rule uses the 10th percentile
SENSITIVITY_CUTOFFS = [5, 10, 20]           # main + two alternative settings

REQUIRED_COLUMNS = ["Width", "Height", "Roi.X1", "Roi.Y1",
                    "Roi.X2", "Roi.Y2", "ClassId", "Path"]
FEATURE_COLUMNS = ["brightness", "contrast", "sharpness"]


# ------------------------------------------------------------------
# Reusable functions
# ------------------------------------------------------------------
def load_annotations(csv_path):
    """Read the annotation CSV and check that the needed columns exist.

    Input:  csv_path (Path) - path to Train.csv
    Return: pandas DataFrame with all annotation rows
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {csv_path}. "
            "Put Train.csv inside the data/ folder (see README).")

    df = pd.read_csv(csv_path)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Malformed annotation file, missing columns: {missing_cols}")

    return df


def make_relative_path(path_text):
    """Turn the Path column into a path relative to the data folder.

    In this version of the dataset the Path column looks like
    '/code/Train/20/00020_00000_00000.png' (a path from another computer),
    so we keep only the part that starts with 'Train/'.

    Input:  path_text (str)
    Return: relative path as str (for example 'Train/20/00020_00000_00000.png'),
            or None if the text does not contain 'Train/'
    """
    path_text = str(path_text).replace("\\", "/")
    position = path_text.find("Train/")
    if position == -1:
        return None
    return path_text[position:]


def check_roi(df):
    """Check the region-of-interest coordinates of every row.

    A ROI is valid when 0 <= X1 < X2 <= Width and 0 <= Y1 < Y2 <= Height.

    Input:  df (DataFrame) with Width, Height and Roi.* columns
    Return: boolean numpy array, True = valid ROI
    """
    x1, y1 = df["Roi.X1"].to_numpy(), df["Roi.Y1"].to_numpy()
    x2, y2 = df["Roi.X2"].to_numpy(), df["Roi.Y2"].to_numpy()
    w, h = df["Width"].to_numpy(), df["Height"].to_numpy()

    valid = (x1 >= 0) & (x1 < x2) & (x2 <= w) & (y1 >= 0) & (y1 < y2) & (y2 <= h)
    return valid


def compute_quality(gray):
    """Compute brightness, contrast and sharpness of a grayscale image.

    brightness = mean gray intensity (0-255)
    contrast   = standard deviation of gray intensity (0-255)
    sharpness  = variance of the Laplacian (no unit, a proxy for sharpness,
                 NOT a human readability score)
    """
    return {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def extract_image_features(image_path, roi=None):
    """Load one image with OpenCV and measure it.

    Input:  image_path (Path), roi (tuple x1, y1, x2, y2) or None
    Return: dict with the measurements on the ROI crop (brightness, contrast,
            sharpness), the same measurements on the full image (full_*),
            the real loaded size and whether the crop was used.
    Raises: FileNotFoundError if the file is missing,
            ValueError if OpenCV cannot read the image.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"missing file: {image_path.name}")

    img = cv2.imread(str(image_path))          # OpenCV loads in BGR order
    if img is None:
        raise ValueError(f"unreadable image: {image_path.name}")

    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    full = compute_quality(gray_full)

    used_crop = False
    gray_crop = gray_full
    if roi is not None:
        x1, y1, x2, y2 = [int(v) for v in roi]
        h, w = gray_full.shape
        if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
            gray_crop = gray_full[y1:y2, x1:x2]
            used_crop = True

    crop = compute_quality(gray_crop)

    result = {
        "loaded_height": gray_full.shape[0],
        "loaded_width": gray_full.shape[1],
        "used_roi_crop": used_crop,
    }
    result.update(crop)
    for key, value in full.items():
        result["full_" + key] = value
    return result


def assign_review_priority(df, low_pct=10):
    """Flag images for human review with a percentile rule (vectorized NumPy).

    An image gets one "issue" for each of these:
      dark          brightness below the low_pct percentile
      low_contrast  contrast   below the low_pct percentile
      blurry        sharpness  below the low_pct percentile
      small         image width below the low_pct percentile
    review_flag = at least one issue.
    priority    = High (2+ issues), Medium (1 issue), Low (0 issues).

    The cutoffs are project triage settings, not official safety standards.

    Input:  df (DataFrame) with brightness, contrast, sharpness, Width
            low_pct (number) percentile used for the cutoffs
    Return: (new DataFrame with flag columns, dict of cutoff values)
    """
    out = df.copy()

    brightness = out["brightness"].to_numpy()
    contrast = out["contrast"].to_numpy()
    sharpness = out["sharpness"].to_numpy()
    width = out["Width"].to_numpy()

    cutoffs = {
        "brightness": np.percentile(brightness, low_pct),
        "contrast": np.percentile(contrast, low_pct),
        "sharpness": np.percentile(sharpness, low_pct),
        "width": np.percentile(width, low_pct),
    }

    dark = brightness < cutoffs["brightness"]
    low_contrast = contrast < cutoffs["contrast"]
    blurry = sharpness < cutoffs["sharpness"]
    small = width < cutoffs["width"]

    n_issues = dark.astype(int) + low_contrast.astype(int) + blurry.astype(int) + small.astype(int)

    out["dark"] = dark
    out["low_contrast"] = low_contrast
    out["blurry"] = blurry
    out["small"] = small
    out["n_issues"] = n_issues
    out["review_flag"] = n_issues >= 1
    out["priority"] = np.select([n_issues >= 2, n_issues == 1], ["High", "Medium"], default="Low")

    return out, cutoffs


# ------------------------------------------------------------------
# The class that organizes the workflow
# ------------------------------------------------------------------
class TrafficSignAudit:
    """Runs the full audit: load -> inspect -> sample -> features -> flags -> plots."""

    def __init__(self, project_root, classes=None, n_per_class=SAMPLE_PER_CLASS, seed=RANDOM_SEED):
        self.root = Path(project_root)
        self.data_dir = self.root / "data"
        self.fig_dir = self.root / "outputs" / "figures"
        self.table_dir = self.root / "outputs" / "processed"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.table_dir.mkdir(parents=True, exist_ok=True)

        self.classes = classes if classes is not None else SELECTED_CLASSES
        self.n_per_class = n_per_class
        self.seed = seed

        self.annotations = None     # all rows (full dataset)
        self.sample = None          # sampled rows for image metrics
        self.features = None        # tidy table, one row per processed image
        self.flagged = None         # features + flag columns (main rule)
        self.cutoffs = None
        self.skipped = []           # list of dicts: file + reason
        self.class_names = {}

    # ---------- loading and inspection ----------
    def load(self):
        """Load Train.csv and signnames.csv (if present)."""
        self.annotations = load_annotations(self.data_dir / "Train.csv")

        names_file = self.data_dir / "signnames.csv"
        if names_file.exists():
            names = pd.read_csv(names_file)
            self.class_names = dict(zip(names["ClassId"], names["SignName"]))
        else:
            print("signnames.csv not found, class numbers will be used as names")

        df = self.annotations
        df["rel_path"] = df["Path"].apply(make_relative_path)
        df["file_exists"] = [
            (p is not None) and (self.data_dir / p).exists() for p in df["rel_path"]
        ]
        df["roi_valid"] = check_roi(df)
        return df

    def label(self, class_id):
        """Short label like '14: Stop' for plots."""
        name = self.class_names.get(class_id, "")
        return f"{class_id}: {name}" if name else str(class_id)

    def inspect(self):
        """Return a small report about the full annotation table."""
        df = self.annotations
        report = {
            "rows (images)": len(df),
            "classes": df["ClassId"].nunique(),
            "duplicate rows": int(df[REQUIRED_COLUMNS].duplicated().sum()),
            "missing values": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
            "paths without 'Train/'": int(df["rel_path"].isna().sum()),
            "image files not found": int((~df["file_exists"]).sum()),
            "invalid ROI rows": int((~df["roi_valid"]).sum()),
        }
        return report

    def class_counts(self):
        """Image count per class from ALL annotation rows (full dataset)."""
        counts = self.annotations.groupby("ClassId").size().rename("n_images").reset_index()
        counts["sign_name"] = counts["ClassId"].map(self.class_names)
        counts["selected"] = counts["ClassId"].isin(self.classes)
        counts = counts.sort_values("n_images", ascending=False)
        counts.to_csv(self.table_dir / "full_class_counts.csv", index=False)
        return counts

    # ---------- sampling ----------
    def make_sample(self):
        """Stratified sample: up to n_per_class images from each selected class."""
        df = self.annotations[self.annotations["ClassId"].isin(self.classes)]
        parts = []
        for class_id in self.classes:
            group = df[df["ClassId"] == class_id]
            n = min(self.n_per_class, len(group))
            parts.append(group.sample(n=n, random_state=self.seed))
        self.sample = pd.concat(parts).reset_index().rename(columns={"index": "annotation_row"})
        return self.sample

    # ---------- feature extraction ----------
    def extract_features(self):
        """Measure every sampled image. Failures are counted, not silently dropped."""
        rows = []
        self.skipped = []

        for _, row in tqdm(self.sample.iterrows(), total=len(self.sample), desc="Measuring images"):
            if row["rel_path"] is None:
                self.skipped.append({"annotation_row": row["annotation_row"], "file": row["Path"],
                                     "reason": "path does not contain 'Train/'"})
                continue

            roi = None
            if row["roi_valid"]:
                roi = (row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"], row["Roi.Y2"])

            try:
                feats = extract_image_features(self.data_dir / row["rel_path"], roi)
            except (FileNotFoundError, ValueError) as error:
                self.skipped.append({"annotation_row": row["annotation_row"],
                                     "file": row["rel_path"], "reason": str(error)})
                continue

            record = {
                "annotation_row": row["annotation_row"],
                "image_path": row["rel_path"],
                "ClassId": row["ClassId"],
                "sign_name": self.class_names.get(row["ClassId"], ""),
                "Width": row["Width"],
                "Height": row["Height"],
                "aspect_ratio": row["Width"] / row["Height"],
                "roi_valid": row["roi_valid"],
            }
            record.update(feats)
            rows.append(record)

        self.features = pd.DataFrame(rows)
        self.features.to_csv(self.table_dir / "image_features.csv", index=False)
        pd.DataFrame(self.skipped, columns=["annotation_row", "file", "reason"]).to_csv(
            self.table_dir / "skipped_files.csv", index=False)

        print(f"Processed: {len(self.features)} | Skipped: {len(self.skipped)}")
        return self.features

    # ---------- flags and summaries ----------
    def flag(self, low_pct=MAIN_CUTOFF):
        """Apply the main review rule."""
        self.flagged, self.cutoffs = assign_review_priority(self.features, low_pct)
        self.flagged.to_csv(self.table_dir / "image_flags.csv", index=False)
        return self.flagged

    def class_summary(self):
        """Mean / median of size and quality measures per class (sampled images)."""
        summary = self.flagged.groupby("ClassId").agg(
            n_sampled=("image_path", "count"),
            width_median=("Width", "median"),
            brightness_mean=("brightness", "mean"),
            brightness_median=("brightness", "median"),
            contrast_mean=("contrast", "mean"),
            contrast_median=("contrast", "median"),
            sharpness_median=("sharpness", "median"),
            flag_rate_pct=("review_flag", "mean"),
        )
        summary["flag_rate_pct"] = summary["flag_rate_pct"] * 100
        summary = summary.round(2)
        summary.insert(0, "sign_name", summary.index.map(self.class_names))
        summary.to_csv(self.table_dir / "class_summary.csv")
        return summary

    def sensitivity(self, settings=SENSITIVITY_CUTOFFS):
        """Flag rate (%) per class under different percentile cutoffs, plus the rank."""
        table = {}
        for pct in settings:
            flagged, _ = assign_review_priority(self.features, pct)
            table[f"P{pct}"] = flagged.groupby("ClassId")["review_flag"].mean() * 100

        result = pd.DataFrame(table).round(1)
        for pct in settings:
            result[f"rank_P{pct}"] = result[f"P{pct}"].rank(ascending=False, method="min").astype(int)
        overall = {f"P{pct}": assign_review_priority(self.features, pct)[0]["review_flag"].mean() * 100
                   for pct in settings}
        result.insert(0, "sign_name", result.index.map(self.class_names))
        result.to_csv(self.table_dir / "sensitivity_check.csv")
        return result, overall

    def roi_vs_full(self, n=50):
        """Compare crop and full-image measurements on a small sample."""
        part = self.features[self.features["used_roi_crop"]].sample(
            n=min(n, len(self.features)), random_state=self.seed)
        rows = []
        for feat in FEATURE_COLUMNS:
            rows.append({
                "feature": feat,
                "crop_mean": part[feat].mean(),
                "full_mean": part["full_" + feat].mean(),
                "mean_difference": (part[feat] - part["full_" + feat]).mean(),
                "correlation": np.corrcoef(part[feat], part["full_" + feat])[0, 1],
            })
        table = pd.DataFrame(rows).round(2)
        table.to_csv(self.table_dir / "roi_vs_full.csv", index=False)
        return table, part

    # ---------- plotting helpers ----------
    def _read_rgb(self, rel_path):
        img = cv2.imread(str(self.data_dir / rel_path))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)    # BGR -> RGB for Matplotlib

    def _save(self, fig, name):
        fig.savefig(self.fig_dir / name, dpi=150, bbox_inches="tight")

    # ---------- figures ----------
    def plot_contact_sheet(self, n_each=6):
        """Figure 1: flagged (top) and unflagged (bottom) example images."""
        flagged = self.flagged[self.flagged["review_flag"]].sort_values("n_issues", ascending=False)
        flagged = flagged.head(40).sample(n=min(n_each, len(flagged)), random_state=self.seed)
        unflagged = self.flagged[~self.flagged["review_flag"]]
        unflagged = unflagged.sample(n=min(n_each, len(unflagged)), random_state=self.seed)

        fig, axes = plt.subplots(2, n_each, figsize=(2.2 * n_each, 6.0))
        for r, (group, title) in enumerate([(flagged, "FLAGGED"), (unflagged, "NOT flagged")]):
            for c in range(n_each):
                ax = axes[r, c]
                ax.axis("off")
                if c >= len(group):
                    continue
                row = group.iloc[c]
                ax.imshow(self._read_rgb(row["image_path"]))
                ax.set_title(f"{title}\nclass {row['ClassId']} | {row['priority']}\n"
                             f"B={row['brightness']:.0f} C={row['contrast']:.0f} S={row['sharpness']:.0f}",
                             fontsize=7)
        fig.suptitle("Figure 1. Contact sheet: flagged (top) vs unflagged (bottom) images "
                     "(B=brightness, C=contrast, S=sharpness)")
        fig.tight_layout()
        fig.subplots_adjust(top=0.84, hspace=0.35)
        self._save(fig, "fig1_contact_sheet.png")
        return fig

    def plot_distributions(self, settings=SENSITIVITY_CUTOFFS):
        """Figure 2: brightness and sharpness histograms with cutoff lines."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        styles = {5: ":", 10: "-", 20: "--"}

        b = self.features["brightness"].to_numpy()
        axes[0].hist(b, bins=40, color="#00728F", edgecolor="white")
        for pct in settings:
            axes[0].axvline(np.percentile(b, pct), color="#C9A84C", linestyle=styles.get(pct, "-"),
                            linewidth=2, label=f"P{pct} = {np.percentile(b, pct):.1f}")
        axes[0].set_title("Brightness distribution")
        axes[0].set_xlabel("Brightness (mean gray level, 0-255)")
        axes[0].set_ylabel("Number of images")
        axes[0].legend()

        s = self.features["sharpness"].to_numpy()
        log_s = np.log10(s + 1)
        axes[1].hist(log_s, bins=40, color="#00728F", edgecolor="white")
        for pct in settings:
            cut = np.percentile(s, pct)
            axes[1].axvline(np.log10(cut + 1), color="#C9A84C", linestyle=styles.get(pct, "-"),
                            linewidth=2, label=f"P{pct} = {cut:.1f}")
        axes[1].set_title("Sharpness distribution (log scale)")
        axes[1].set_xlabel("log10(Laplacian variance + 1)")
        axes[1].set_ylabel("Number of images")
        axes[1].legend()

        fig.suptitle("Figure 2. Distributions with percentile cutoff lines (P10 = main rule)")
        fig.tight_layout()
        self._save(fig, "fig2_distributions_cutoffs.png")
        return fig

    def plot_class_boxplots(self):
        """Figure 3: brightness, contrast and sharpness by class."""
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        labels = [str(c) for c in self.classes]
        for ax, feat in zip(axes, FEATURE_COLUMNS):
            data = [self.features.loc[self.features["ClassId"] == c, feat] for c in self.classes]
            ax.boxplot(data, tick_labels=labels, showfliers=False)
            ax.set_title(feat.capitalize())
            ax.set_xlabel("Class ID")
            ax.set_ylabel(feat + (" (Laplacian variance)" if feat == "sharpness" else " (0-255)"))
        fig.suptitle("Figure 3. Quality measures by class (sampled images, outliers hidden)")
        fig.tight_layout()
        self._save(fig, "fig3_class_boxplots.png")
        return fig

    def plot_flag_rate(self, sens_table, settings=SENSITIVITY_CUTOFFS):
        """Figure 4: review-flag rate by class for each cutoff setting."""
        fig, ax = plt.subplots(figsize=(11, 4.8))
        x = np.arange(len(sens_table))
        width = 0.8 / len(settings)
        colors = ["#9FD3DF", "#00728F", "#00546A"]
        for i, pct in enumerate(settings):
            ax.bar(x + i * width, sens_table[f"P{pct}"], width,
                   label=f"P{pct} cutoff", color=colors[i % len(colors)])
        ax.set_xticks(x + width * (len(settings) - 1) / 2)
        ax.set_xticklabels([self.label(c) for c in sens_table.index], rotation=20, ha="right", fontsize=8)
        ax.set_xlabel("Sign class")
        ax.set_ylabel("Flagged images (%)")
        ax.set_title("Figure 4. Review-flag rate by class under three cutoff settings")
        ax.legend()
        fig.tight_layout()
        self._save(fig, "fig4_flag_rate_by_class.png")
        return fig

    def plot_size_contrast(self):
        """Figure 5: image width and contrast by class."""
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        labels = [str(c) for c in self.classes]

        widths = [self.features.loc[self.features["ClassId"] == c, "Width"] for c in self.classes]
        axes[0].boxplot(widths, tick_labels=labels, showfliers=False)
        axes[0].set_title("Image width by class")
        axes[0].set_xlabel("Class ID")
        axes[0].set_ylabel("Width (pixels)")

        means = self.features.groupby("ClassId")["contrast"].mean().reindex(self.classes)
        stds = self.features.groupby("ClassId")["contrast"].std().reindex(self.classes)
        axes[1].bar(labels, means, yerr=stds, color="#00728F", capsize=4)
        axes[1].set_title("Mean contrast by class (error bar = 1 std)")
        axes[1].set_xlabel("Class ID")
        axes[1].set_ylabel("Contrast (gray std, 0-255)")

        fig.suptitle("Figure 5. Image size and contrast by class")
        fig.tight_layout()
        self._save(fig, "fig5_size_contrast_by_class.png")
        return fig

    def plot_association(self):
        """Figure 6: sharpness vs contrast and brightness (association only)."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        log_s = np.log10(self.features["sharpness"] + 1)
        for ax, feat in zip(axes, ["contrast", "brightness"]):
            ax.scatter(log_s, self.features[feat], s=6, alpha=0.4, color="#00728F")
            r = self.features[["sharpness", feat]].corr(method="spearman").iloc[0, 1]
            ax.set_title(f"Sharpness vs {feat} (Spearman r = {r:.2f})")
            ax.set_xlabel("log10(sharpness + 1)")
            ax.set_ylabel(f"{feat} (0-255)")
        fig.suptitle("Figure 6. Association between sharpness and other measures (not causation)")
        fig.tight_layout()
        self._save(fig, "fig6_sharpness_association.png")
        return fig

    def pick_examples(self):
        """Pick 3 images that explain the rule: darkest, blurriest, a clear one."""
        df = self.flagged
        darkest = df.sort_values("brightness").iloc[0]
        blurriest = df.drop(index=darkest.name).sort_values("sharpness").iloc[0]
        clear = df[~df["review_flag"]]
        clear = clear.iloc[(clear["sharpness"] - clear["sharpness"].median()).abs().argsort()].iloc[0]
        return [("Darkest image", darkest), ("Lowest sharpness", blurriest), ("Typical unflagged", clear)]

    def plot_examples(self):
        """Figure 7: three example images with their measurements."""
        examples = self.pick_examples()
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
        for ax, (title, row) in zip(axes, examples):
            ax.imshow(self._read_rgb(row["image_path"]))
            ax.set_title(f"{title}\n{self.label(row['ClassId'])}", fontsize=9)
            ax.set_xlabel(f"brightness {row['brightness']:.1f} | contrast {row['contrast']:.1f}\n"
                          f"sharpness {row['sharpness']:.1f} | width {row['Width']} px\n"
                          f"priority: {row['priority']}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("Figure 7. Three examples that illustrate the review rule")
        fig.tight_layout()
        self._save(fig, "fig7_three_examples.png")
        return fig

    def plot_roi_vs_full(self, part):
        """Figure 8: crop vs full-image measurements on a small sample."""
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
        for ax, feat in zip(axes, FEATURE_COLUMNS):
            x, y = part["full_" + feat], part[feat]
            ax.scatter(x, y, s=14, color="#00728F")
            low, high = min(x.min(), y.min()), max(x.max(), y.max())
            ax.plot([low, high], [low, high], color="#C9A84C", linestyle="--", label="crop = full")
            ax.set_title(feat.capitalize())
            ax.set_xlabel("Full image")
            ax.set_ylabel("ROI crop")
            ax.legend(fontsize=8)
        fig.suptitle(f"Figure 8. ROI crop vs full image (n = {len(part)})")
        fig.tight_layout()
        self._save(fig, "fig8_roi_vs_full.png")
        return fig
