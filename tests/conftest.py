import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

# Invented volumes that copy the file naming and both intensity scales
VOLUMES = [
    "coronacases_001", "coronacases_002", "coronacases_003",
    "radiopaedia_10_85902_1", "radiopaedia_10_85902_3", "radiopaedia_14_85914_0",
    "radiopaedia_29_86490_1", "radiopaedia_29_86491_1",
]


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    """Noise with a bright square as the 'infection': no real CT data."""
    root = tmp_path_factory.mktemp("dataset")
    (root / "ct_scans").mkdir()
    (root / "infection_mask").mkdir()
    rng = np.random.default_rng(0)
    rows = ["ct_scan,infection_mask"]

    for name in VOLUMES:
        is_hu = name.startswith("coronacases")
        ct = rng.integers(-1000, -700, (160, 160, 6)) if is_hu else rng.integers(0, 60, (160, 160, 6))
        mask = np.zeros(ct.shape, dtype="uint8")
        mask[40:80, 60:100, 2:5] = 1
        ct[mask == 1] = 50 if is_hu else 220

        nib.save(nib.Nifti1Image(ct.astype("int16"), np.eye(4)), root / "ct_scans" / f"{name}.nii")
        nib.save(nib.Nifti1Image(mask, np.eye(4)), root / "infection_mask" / f"{name}.nii")
        rows.append(f"../input/covid19-ct-scans/ct_scans/{name}.nii,"
                    f"../input/covid19-ct-scans/infection_mask/{name}.nii")

    (root / "metadata.csv").write_text("\n".join(rows))
    return root
