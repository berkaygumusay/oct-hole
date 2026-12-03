# OCT Hole — Retinal Cavity Segmentation and Area Measurement

This research project segments dark cavities in optical coherence tomography (OCT) B-scans around the macula. The source COCO annotations use one foreground class, `hole`, for areas that include central openings and cyst-like intraretinal spaces. The pipeline estimates their cross-sectional area per B-scan.

## Workflow

1. Pair each scan with a binary reference mask and crop both to the OCT panel. Resize them to 256 × 256 using nearest-neighbor interpolation for masks.
2. Train a compact U-Net with a sigmoid foreground channel and binary cross-entropy. Choose the checkpoint using validation loss and evaluate the raw prediction on the held-out test split.
3. Dilate the candidate region with a 2 × 2 kernel. Refine it by retaining low-intensity pixels inside the candidate region. The measurement notebook supports Otsu thresholding within the region and local Niblack thresholding.
4. Inspect foreground IoU for the raw, dilated and refined masks. Count the retained pixels and optionally export a local PDF with scan overlays and area estimates.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`notebooks/01_train_and_evaluate.ipynb`](notebooks/01_train_and_evaluate.ipynb) | Configure local data, train and evaluate the segmentation model. |
| [`notebooks/02_refine_and_measure.ipynb`](notebooks/02_refine_and_measure.ipynb) | Compare mask refinement methods, measure area and optionally export a report. |
| [`oct/data.py`](oct/data.py) | Pair scan/mask files by stem, apply the same crop and calculate foreground IoU. |
| [`oct/models.py`](oct/models.py) | Define the compact U-Net and the convolutional variants explored in the source projects. |
| [`oct/measure.py`](oct/measure.py) | Dilate and refine masks, count pixels and convert calibrated counts to area. |

## Setup

Use Python 3.11 and run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

## Local data and checkpoints

Provide rasterized binary reference masks. The loader expects the same filename stem and original dimensions for each scan and its mask. Masks use black background and white foreground. If the source annotations are in COCO format, rasterize their polygons at the scan's original dimensions before loading.

```text
data/
├── train/
├── train_masks/
├── val/
├── val_masks/
├── test/
└── test_masks/
checkpoints/       # local model weights
results/           # optional local PDF report
```

The archived collection contains **1,077 scans and masks**, with **861 train** and **216 test** files in its historical split. The COCO export includes **2,159 annotations across 1,070 scans**. There is also a separate control-group collection in the original project. Build train, validation and test groups by patient for new experiments, with all visits and B-scans from one patient assigned to the same group. Images, masks, annotations, weights and case reports stay local.

## Running the notebooks

1. In **01_train_and_evaluate**, set `DATA` and confirm `LOAD_OPTIONS`. The default crop is `(490, 0, 1260, 500)` in Pillow's left, top, right, bottom coordinate order. The original files include two screenshot widths. `pad_crop=True` retains the original black padding for crops that extend beyond a screenshot. Review the field of view for each export format. Set `crop=None` for already-cropped, aligned scans and masks.
2. Train the default `compact` model and review the held-out predictions. It rescales RGB byte inputs internally. The archived cavity checkpoint labeled `u_net_hole` uses this topology. To run with compatible local weights, point the measurement notebook's `load_weights` call to the checkpoint.
3. In **02_refine_and_measure**, use the same crop and model settings. Set `REFINEMENT` to `"otsu"` or `"niblack"`. Set `WRITE_REPORT=True` to create `results/cavity_areas.pdf`.
4. Leave `SPACING_UM = None` to report pixel counts. For calibrated area, supply `(dx, dy)` in µm per pixel **on the processed grid**. The notebook calculates `area_mm2 = foreground_pixels × dx × dy / 1,000,000`. Account for cropping and resizing when deriving grid spacing from the original acquisition.

## Archived results and interpretation

The original `holefiller` experiment reported a mean per-image Jaccard score of **0.680** for dilated masks and a median of **0.749**. An archived cell reported IoU of 1.0 after comparing a reference mask array with itself. The evaluation in this repository compares predictions with matched reference masks and reports how many scans contribute to the mean. An empty prediction paired with a nonempty reference scores zero. A pair of empty masks has no foreground IoU.

The original experiments included a preliminary preprocessing pass using the shared choroid U-Net and a separate batch-normalized variant. The default workflow here uses the dedicated cavity U-Net. It uses explicit file pairing and computes Otsu's threshold only from candidate-region pixels, so historical and new measurements can differ. Areas are estimates on individual B-scans. The single foreground class gives no clinical subtype, and this pipeline does not measure cavity volume.

## Further reading

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [Deep learning for detection and quantification of intraretinal cystoid fluid in OCT](https://pubmed.ncbi.nlm.nih.gov/29675301/)
- [Macular hole morphology and measurement using automated OCT segmentation](https://bmjophth.bmj.com/content/5/1/e000404)
