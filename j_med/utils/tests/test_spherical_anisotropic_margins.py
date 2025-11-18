import unittest
import numpy as np
from j_med.utils.spherical_anisotropic_margins import create_spherical_anisotropic_margin_mask

class TestSphericalAnisotropicMargins(unittest.TestCase):

    def test_anterior_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a 20mm margin in the anterior direction
        margins = {'anterior': 20}

        # Generate the expanded mask
        expanded_mask = create_spherical_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion only occurs in the anterior direction (+Y)
        self.assertTrue(np.any(expanded_mask[50, 51:71, 50]))
        self.assertFalse(np.any(expanded_mask[50, :50, 50]))

    def test_posterior_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a 20mm margin in the posterior direction
        margins = {'posterior': 20}

        # Generate the expanded mask
        expanded_mask = create_spherical_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion only occurs in the posterior direction (-Y)
        self.assertTrue(np.any(expanded_mask[50, 30:50, 50]))
        self.assertFalse(np.any(expanded_mask[50, 51:, 50]))

    def test_superior_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a 20mm margin in the superior direction
        margins = {'superior': 20}

        # Generate the expanded mask
        expanded_mask = create_spherical_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion only occurs in the superior direction (+Z)
        self.assertTrue(np.any(expanded_mask[51:71, 50, 50]))
        self.assertFalse(np.any(expanded_mask[:50, 50, 50]))

    def test_inferior_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a 20mm margin in the inferior direction
        margins = {'inferior': 20}

        # Generate the expanded mask
        expanded_mask = create_spherical_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion only occurs in the inferior direction (-Z)
        self.assertTrue(np.any(expanded_mask[30:50, 50, 50]))
        self.assertFalse(np.any(expanded_mask[51:, 50, 50]))

    def test_anterolateral_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a 20mm margin in the anterolateral direction
        margins = {'anterolateral': 20}

        # Generate the expanded mask
        expanded_mask = create_spherical_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion occurs in the anterolateral quadrant (+X, +Y)
        self.assertTrue(expanded_mask[50, 51, 51])
        self.assertTrue(expanded_mask[50, 60, 60])
        self.assertTrue(expanded_mask[50, 50, 70])
        self.assertTrue(expanded_mask[50, 70, 50])
        self.assertFalse(np.any(expanded_mask[:, :, :50]))
        self.assertFalse(np.any(expanded_mask[:, :50, :]))

    def test_anterior_right_expansion(self):
        # Create a 100x100x100 volume with a single voxel at the center
        base_mask = np.zeros((100, 100, 100), dtype=bool)
        base_mask[50, 50, 50] = True

        # Define a 20mm margin in the anterior_right direction
        margins = {'anterior_right': 20}

        # Generate the expanded mask
        expanded_mask = create_spherical_anisotropic_margin_mask(base_mask, margins)

        # Check that the expansion occurs in the anterior-right quadrant (+X, +Y)
        self.assertTrue(expanded_mask[50, 51, 51])
        self.assertTrue(expanded_mask[50, 60, 60])
        self.assertTrue(expanded_mask[50, 50, 70])
        self.assertTrue(expanded_mask[50, 70, 50])
        self.assertFalse(np.any(expanded_mask[:, :50, :50]))
        self.assertFalse(np.any(expanded_mask[:, 51:, :50]))
        self.assertFalse(np.any(expanded_mask[:, :50, 51:]))

if __name__ == '__main__':
    unittest.main()
