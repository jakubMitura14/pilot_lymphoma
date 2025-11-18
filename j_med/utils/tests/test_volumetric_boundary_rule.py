import unittest
import numpy as np
from j_med.utils.volumetric_boundary_rule import (
    mask_anterior_to,
    mask_posterior_to,
    mask_superior_to,
    mask_inferior_to,
    mask_medial_to,
    mask_lateral_to,
    apply_volumetric_boundary_rule,
)

class TestVolumetricBoundaryRule(unittest.TestCase):

    def test_mask_anterior_to(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[50, 70, 50] = True
        mask = mask_anterior_to(landmark_mask)
        self.assertTrue(np.all(mask[:, 70:, :]))
        self.assertFalse(np.any(mask[:, :70, :]))

    def test_mask_posterior_to(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[50, 30, 50] = True
        mask = mask_posterior_to(landmark_mask)
        self.assertTrue(np.all(mask[:, :31, :]))
        self.assertFalse(np.any(mask[:, 31:, :]))

    def test_mask_superior_to(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[70, 50, 50] = True
        mask = mask_superior_to(landmark_mask)
        self.assertTrue(np.all(mask[70:, :, :]))
        self.assertFalse(np.any(mask[:70, :, :]))

    def test_mask_inferior_to(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[30, 50, 50] = True
        mask = mask_inferior_to(landmark_mask)
        self.assertTrue(np.all(mask[:31, :, :]))
        self.assertFalse(np.any(mask[31:, :, :]))

    def test_mask_medial_to_right(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[50, 50, 70] = True
        mask = mask_medial_to(landmark_mask)
        self.assertTrue(np.all(mask[:, :, :71]))
        self.assertFalse(np.any(mask[:, :, 71:]))

    def test_mask_medial_to_left(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[50, 50, 30] = True
        mask = mask_medial_to(landmark_mask)
        self.assertTrue(np.all(mask[:, :, 30:]))
        self.assertFalse(np.any(mask[:, :, :30]))

    def test_mask_lateral_to_right(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[50, 50, 70] = True
        mask = mask_lateral_to(landmark_mask)
        self.assertTrue(np.all(mask[:, :, 70:]))
        self.assertFalse(np.any(mask[:, :, :70]))

    def test_mask_lateral_to_left(self):
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[50, 50, 30] = True
        mask = mask_lateral_to(landmark_mask)
        self.assertTrue(np.all(mask[:, :, :31]))
        self.assertFalse(np.any(mask[:, :, 31:]))

    def test_apply_volumetric_boundary_rule(self):
        landmarks = {
            'L_Posterior': np.zeros((100, 100, 100), dtype=bool),
            'L_Anterior': np.zeros((100, 100, 100), dtype=bool),
        }
        landmarks['L_Posterior'][50, 30, 50] = True
        landmarks['L_Anterior'][50, 70, 50] = True

        target_mask = apply_volumetric_boundary_rule(landmarks)

        self.assertTrue(np.all(target_mask[:, 30:71, :]))

if __name__ == '__main__':
    unittest.main()
