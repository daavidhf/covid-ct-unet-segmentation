"""Load the CT volumes and turn them into 128x128 slices."""

from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd

IMG_SIZE = (128, 128)

# Lung window: level -600 HU, width 1500 HU
HU_MIN, HU_MAX = -1350, 150


def read_volume(path):
    """Return a NIfTI volume as a (height, width, slices) array."""
    return np.rot90(nib.load(path).get_fdata(dtype=np.float32))


def window_ct(ct):
    """Map a CT volume to the 0-255 range.

    The coronacases volumes are stored in Hounsfield units, so they contain
    negative values. The Radiopaedia volumes were already exported as 0-255
    grey levels and are returned unchanged.
    """
    if ct.min() >= 0:
        return ct
    ct = np.clip(ct, HU_MIN, HU_MAX)
    return (ct - HU_MIN) / (HU_MAX - HU_MIN) * 255


def resize_slices(volume, interpolation):
    """Resize every slice of a volume and stack them on the first axis."""
    return np.stack([
        cv2.resize(volume[:, :, i], dsize=IMG_SIZE, interpolation=interpolation)
        for i in range(volume.shape[2])
    ]).astype("uint8")


def patient_id(filename):
    """Return the case a volume belongs to.

    Radiopaedia names contain the case number followed by the study number, and
    two cases contribute two volumes each (10_85902_1 and 10_85902_3, 29_86490_1
    and 29_86491_1). Those must never be separated by a split.

    >>> patient_id("coronacases_001.nii")
    'coronacases_001'
    >>> patient_id("radiopaedia_29_86491_1.nii")
    'radiopaedia_29'
    """
    parts = Path(filename).name.split(".")[0].split("_")
    return "_".join(parts[:2])


def load_dataset(data_dir):
    """Load all volumes listed in metadata.csv.

    Returns the CT slices, the infection masks and the patient of each slice.
    """
    data_dir = Path(data_dir)
    metadata = pd.read_csv(data_dir / "metadata.csv")

    images, masks, patients = [], [], []
    for row in metadata.itertuples():
        # The CSV keeps the original Kaggle paths: only folder and name are used
        ct_path = data_dir.joinpath(*Path(row.ct_scan).parts[-2:])
        mask_path = data_dir.joinpath(*Path(row.infection_mask).parts[-2:])

        ct = window_ct(read_volume(ct_path))
        mask = read_volume(mask_path)
        if ct.shape != mask.shape:
            raise ValueError(f"{ct_path.name} and {mask_path.name} have different shapes")

        images.append(resize_slices(ct, cv2.INTER_AREA))
        # Nearest neighbour keeps the labels 0/1 at the lesion borders
        masks.append(resize_slices(mask, cv2.INTER_NEAREST))
        patients += [patient_id(mask_path)] * ct.shape[2]

    images = np.concatenate(images)[..., np.newaxis]
    masks = np.concatenate(masks)[..., np.newaxis]
    return images, masks, np.array(patients)
