"""Two ways of splitting the slices: by slice (original project) and by patient."""

import numpy as np


def slice_split(n_slices, val_fraction=0.1, seed=18):
    """Random split of individual slices, as in the original project.

    Neighbouring slices of one patient end up on both sides, so the resulting
    scores are optimistic. Kept only as a reference.
    """
    order = np.random.RandomState(seed).permutation(n_slices)
    n_val = int(np.ceil(n_slices * val_fraction))
    return {"train": order[n_val:], "val": order[:n_val]}


def patient_folds(patients, n_folds=5, seed=18):
    """Assign each patient to a fold, spreading both data sources evenly."""
    rng = np.random.RandomState(seed)
    unique = np.unique(patients)
    sources = np.array([p.split("_")[0] for p in unique])

    ordered = []
    for source in np.unique(sources):
        ordered += list(rng.permutation(unique[sources == source]))
    return {str(patient): i % n_folds for i, patient in enumerate(ordered)}


def patient_split(patients, fold=0, n_folds=5, seed=18):
    """Train, validation and test slices with no patient in common.

    One fold is the test set, the next one is the validation set used to choose
    the checkpoint, and the rest are used for training. Running every fold tests
    each patient exactly once.
    """
    if n_folds < 3:
        raise ValueError("At least 3 folds are needed for train, validation and test")
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be between 0 and {n_folds - 1}")

    folds = patient_folds(patients, n_folds, seed)
    fold_of_slice = np.array([folds[p] for p in patients])
    val_fold = (fold + 1) % n_folds
    return {
        "train": np.flatnonzero((fold_of_slice != fold) & (fold_of_slice != val_fold)),
        "val": np.flatnonzero(fold_of_slice == val_fold),
        "test": np.flatnonzero(fold_of_slice == fold),
    }
