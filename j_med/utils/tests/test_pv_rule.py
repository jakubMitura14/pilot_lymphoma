import unittest
import numpy as np
from j_med.utils.pv_rule import isotropic_dilation, apply_pv_rule

class TestPVRule(unittest.TestCase):

    def test_isotropic_dilation(self):
        # Create a 100x100x100 volume with a single voxel at the center
        mask = np.zeros((100, 100, 100), dtype=bool)
        mask[50, 50, 50] = True

        # Perform an isotropic dilation of 10mm
        dilated_mask = isotropic_dilation(mask, 10.0)

        # Check that the dilated mask has the correct volume (approximately a sphere of radius 10)
        expected_volume = 4/3 * np.pi * 10**3
        self.assertAlmostEqual(np.sum(dilated_mask), expected_volume, delta=0.5 * expected_volume)

    def test_apply_pv_rule(self):
        # Create landmark masks and margins
        l1_primary = np.zeros((100, 100, 100), dtype=bool)
        l1_primary[50, 50, 50] = True
        l2_vector = np.zeros((100, 100, 100), dtype=bool)
        l2_vector[50, 60, 50] = True
        margins = {'anterior': 20}

        # Apply the P+V rule
        target_mask = apply_pv_rule(l1_primary, l2_vector, margins)

        # Check that the target mask contains the base margin and the vector expansion
        base_margin = isotropic_dilation(l1_primary, 7.0)
        self.assertTrue(np.all(np.logical_or(np.logical_not(base_margin), target_mask)))
        self.assertTrue(np.any(target_mask[50, 51:71, 50]))

if __name__ == '__main__':
    unittest.main()
