# COVID-19 Infection Segmentation in Lung CT

Outlining infected lung tissue in CT slices with a small U-Net-like network trained from scratch,
on 20 public CT volumes where infection covers less than 1% of the pixels.

Three-person team project for the **Deep Learning** course, MSc in Health Data Science (URV).

## Key results

> These are the results of the original course project, which split the data **by slice**. Slices from one
> patient can fall on both sides, and the same slices were used to choose the checkpoint and to score it,
> so the figures are probably optimistic. The patient-level split in this repository has been tested on
> synthetic volumes but **not yet trained on the real data**.

| Metric (infection class) | Validation, split by slice |
|---|---|
| Dice | 0.834 |
| IoU | 0.715 |
| Precision | 0.860 |
| Recall | 0.810 |

Pixel accuracy was 99.74%, but predicting "no infection" everywhere already gives 99.21%, so it says
little about this problem.

**Start with the [notebook](notebooks/covid_ct_segmentation.ipynb):** it walks through the original project step by step,
with its results.

## Methods

1. **Intensity harmonisation** (`src/data.py`): ten volumes are stored in Hounsfield units and ten as 0–255
   grey levels. The first group is clipped to a lung window (level −600 HU, width 1500 HU) and rescaled to 0–255.
2. **Slices:** 3,520 axial slices resized to 128×128, with nearest-neighbour interpolation for the masks.
3. **Model** (`src/model.py`): encoder-decoder with Xception-style separable convolutions and residual
   shortcuts, 2.06M parameters. Unlike the original U-Net, it has no skip connections from encoder to decoder.
4. **Training** (`src/train.py`): 25 epochs, batch size 8, RMSprop, cross-entropy. The checkpoint with the lowest
   validation loss is the one evaluated.

## Validation by patient

`src/splits.py` builds five folds in which no patient is shared between training, validation and test:

- The 20 volumes come from 18 cases. Two Radiopaedia cases contribute two volumes each, and these stay together.
- Each fold contains cases from both data sources.
- The checkpoint is chosen on the validation fold and scored on a separate test fold.
- Metrics are reported overall and for each patient, because the infected area varies widely between patients.

The original split is still available with `--split slice`.

## Limitations

- **Small dataset:** 18 cases, all with COVID-19, so there are no healthy lungs or other pneumonias.
- **2D and low resolution:** slices are processed independently at 128×128, which loses small lesions.
- **Class imbalance** is not addressed in the loss. A Dice or focal loss is a natural next step.

This is coursework, not a tool for clinical use.

## Data access

**This repository contains no CT images, masks or trained weights.** The scans come from the Coronacases
Initiative and Radiopaedia, and were annotated by Ma et al. The authors describe the dataset as CC BY-NC-SA,
while its Zenodo page lists CC BY 4.0. Check the terms before reusing it.

- Original release: [Zenodo 3757476](https://zenodo.org/records/3757476)
- The code expects the layout of the Kaggle version, `covid19-ct-scans`:

```
data/covid19-ct-scans/
├── metadata.csv
├── ct_scans/
└── infection_mask/
```

## Running the code

```bash
pip install -r requirements.txt

# Patient-level split: run it for folds 0 to 4
python src/train.py --data-dir data/covid19-ct-scans --split patient --fold 0

# Split by slice, as in the original project
python src/train.py --data-dir data/covid19-ct-scans --split slice
```

To run the notebook instead: `jupyter notebook notebooks/covid_ct_segmentation.ipynb`. With the dataset, it also
shows figures with CT slices, so clear them before committing.

Each run of `train.py` saves the model and a `metrics.json` file in `outputs/`. A GPU is recommended.

The tests use synthetic volumes, so they do not need the dataset:

```bash
python -m pytest tests
```

## Credits

- The network is the one in the Keras example
  [Image segmentation with a U-Net-like architecture](https://keras.io/examples/vision/oxford_pets_image_segmentation/)
  by François Chollet (Apache License 2.0, see `third_party/`), as provided in the course materials.
- The course also set the task, the image size and the training settings. In the notebook, the function that reads
  the volumes, the batch generator and the Dice function are also provided by the course or adapted from it.

## References

- Ma, J., et al. (2021). Toward data-efficient learning: A benchmark for COVID-19 CT lung and infection segmentation. *Medical Physics*, 48(3), 1197–1210. https://doi.org/10.1002/mp.14676
- Ma, J., et al. (2020). *COVID-19 CT Lung and Infection Segmentation Dataset* (version 1.0). Zenodo. https://doi.org/10.5281/zenodo.3757476
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015*.
