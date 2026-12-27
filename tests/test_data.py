import numpy as np

from data import load_dataset, patient_id, window_ct


def test_hounsfield_values_are_windowed():
    ct = np.array([-3000.0, -1350.0, -600.0, 150.0, 2000.0])
    np.testing.assert_allclose(window_ct(ct), [0, 0, 127.5, 255, 255])


def test_grey_levels_are_left_unchanged():
    ct = np.array([0.0, 100.0, 255.0])
    np.testing.assert_array_equal(window_ct(ct), ct)


def test_volumes_of_one_case_share_the_patient():
    assert patient_id("radiopaedia_29_86490_1.nii") == patient_id("radiopaedia_29_86491_1.nii")
    assert patient_id("radiopaedia_4_85506_1.nii") != patient_id("radiopaedia_40_86625_0.nii")
    assert patient_id("coronacases_001.nii") != patient_id("coronacases_010.nii")


def test_load_dataset(synthetic_dataset):
    images, masks, patients = load_dataset(synthetic_dataset)
    assert images.shape == masks.shape == (48, 128, 128, 1)
    assert images.dtype == np.uint8
    assert set(np.unique(masks)) == {0, 1}
    assert len(np.unique(patients)) == 6
    # The infection is brighter than the background in both sources
    assert images[masks == 1].min() > images[masks == 0].max()
