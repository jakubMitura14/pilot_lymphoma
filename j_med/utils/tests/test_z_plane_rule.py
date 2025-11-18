import unittest
import numpy as np
from j_med.utils.z_plane_rule import z_plane_mask, apply_z_plus_i_rule

class TestZPlaneRule(unittest.TestCase):

    def test_z_plane_mask(self):
        # Create a 100x100x100 volume with a landmark at z=30 and z=70
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[30, 50, 50] = True
        landmark_mask[70, 50, 50] = True

        # Generate the z-plane mask
        z_mask = z_plane_mask(landmark_mask)

        # Check that the mask is True between z=30 and z=70
        self.assertTrue(np.all(z_mask[30:71, :, :]))
        self.assertFalse(np.any(z_mask[:30, :, :]))
        self.assertFalse(np.any(z_mask[71:, :, :]))

    def test_apply_z_plus_i_rule(self):
        # Create margin masks and a landmark mask
        margin1 = np.ones((100, 100, 100), dtype=bool)
        margin2 = np.ones((100, 100, 100), dtype=bool)
        landmark_mask = np.zeros((100, 100, 100), dtype=bool)
        landmark_mask[30, 50, 50] = True
        landmark_mask[70, 50, 50] = True

        # Apply the Z+I rule
        target_mask = apply_z_plus_i_rule(margin1, margin2, landmark_mask)

        # Check that the target mask is the intersection of the margins and the z-plane mask
        z_mask = z_plane_mask(landmark_mask)
        expected_mask = np.logical_and(margin1, np.logical_and(margin2, z_mask))
        self.assertTrue(np.all(target_mask == expected_mask))

if __name__ == '__main__':
    unittest.main()
