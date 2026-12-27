import numpy as np
import pytest

from splits import patient_folds, patient_split, slice_split

# Same composition as the real dataset: 20 volumes from 18 patients
PATIENTS = np.repeat(
    [f"coronacases_{i:03d}" for i in range(1, 11)]
    + [f"radiopaedia_{i}" for i in (10, 10, 14, 27, 29, 29, 36, 40, 4, 7)],
    5,
)


@pytest.mark.parametrize("fold", range(5))
def test_no_patient_is_shared(fold):
    split = patient_split(PATIENTS, fold)
    groups = [set(PATIENTS[indices]) for indices in split.values()]
    assert all(groups)
    assert sum(len(g) for g in groups) == len(set.union(*groups)) == 18
    assert sum(len(i) for i in split.values()) == len(PATIENTS)


def test_every_patient_is_tested_once():
    tested = [p for fold in range(5) for p in set(PATIENTS[patient_split(PATIENTS, fold)["test"]])]
    assert sorted(tested) == sorted(set(PATIENTS))


def test_every_fold_has_both_sources():
    folds = patient_folds(PATIENTS)
    for fold in range(5):
        assert {p.split("_")[0] for p, f in folds.items() if f == fold} == {"coronacases", "radiopaedia"}


def test_slice_split_shares_patients():
    split = slice_split(len(PATIENTS))
    assert len(split["val"]) == 10
    assert not set(split["train"]) & set(split["val"])
    assert set(PATIENTS[split["train"]]) & set(PATIENTS[split["val"]])


def test_invalid_folds_are_rejected():
    with pytest.raises(ValueError):
        patient_split(PATIENTS, fold=5)
    with pytest.raises(ValueError):
        patient_split(PATIENTS, n_folds=2)
