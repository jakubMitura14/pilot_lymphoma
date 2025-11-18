import numpy as np
from scipy import ndimage

def create_box_anisotropic_margin_mask(base_mask, margins, spacing=(1.0, 1.0, 1.0)):
    """
    Generates a directional expansion (margin) from a 3D binary mask using
    an axis-aligned box filter.

    Parameters
    ----------
    base_mask : np.ndarray (bool)
        The 3D binary boolean mask (True = object, False = background).
        Assumed orientation is RAS+ (Right, Anterior, Superior).
    margins : dict
        Dictionary mapping directions to margins in mm.
        Keys: 'x', 'y', 'z'.
        Values: float (margin in mm).
    spacing : tuple of float
        Voxel spacing in mm (sx, sy, sz).

    Returns
    -------
    np.ndarray (bool)
        The expanded boolean mask.
    """
    # Ensure mask is boolean
    input_mask = base_mask.astype(bool)

    # Invert the mask to get the distance from the background to the mask
    dist_map, indices = ndimage.distance_transform_edt(
        np.logical_not(input_mask),
        sampling=spacing,
        return_indices=True
    )

    # Get the coordinates of the nearest mask voxel for each background voxel
    nearest_mask_coords = np.array([indices[0], indices[1], indices[2]])

    # Get the coordinates of each background voxel
    grid_indices = np.indices(input_mask.shape)

    # Calculate the displacement vector
    displacement_vectors = (grid_indices - nearest_mask_coords) * np.array(spacing).reshape(3, 1, 1, 1)

    # Check if the displacement is within the margins
    in_margin = (np.abs(displacement_vectors[2]) <= margins.get('x', 0)) & \
                (np.abs(displacement_vectors[1]) <= margins.get('y', 0)) & \
                (np.abs(displacement_vectors[0]) <= margins.get('z', 0))

    # Create the expanded mask
    expanded_mask = input_mask | in_margin

    return expanded_mask
