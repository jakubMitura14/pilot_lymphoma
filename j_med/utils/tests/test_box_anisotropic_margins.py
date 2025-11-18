import unittest
import numpy as np
from j_med.utils.box_anisotropic_margins import create_box_anisotropic_margin_mask

class TestBoxAnisotropicMargins(unittest.TestCase):

    def test_box_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a margin of 10mm in x, 20mm in y, and 30mm in z
        margins = {'x': 10, 'y': 20, 'z': 30}

        # Generate the expanded mask
        expanded_mask = create_box_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion is within the specified margins
        self.assertTrue(np.all(expanded_mask[20:81, 30:71, 40:61]))
        self.assertFalse(np.any(expanded_mask[:20, :, :]))
        self.assertFalse(np.any(expanded_mask[81:, :, :]))
        self.assertFalse(np.any(expanded_mask[:, :30, :]))
        self.assertFalse(np.any(expanded_mask[:, 71:, :]))
        self.assertFalse(np.any(expanded_mask[:, :, :40]))
        self.assertFalse(np.any(expanded_mask[:, :, 61:]))

if __name__ == '__main__':
    unittest.main()
