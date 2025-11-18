import numpy as np
from scipy import ndimage
from j_med.utils.spherical_anisotropic_margins import create_spherical_anisotropic_margin_mask

def isotropic_dilation(mask, distance_mm, spacing=(1.0, 1.0, 1.0)):
    """
    Performs an isotropic dilation on a 3D binary mask.

    Parameters
    ----------
    mask : np.ndarray (bool)
        The 3D binary boolean mask.
    distance_mm : float
        The dilation distance in mm.
    spacing : tuple of float
        Voxel spacing in mm (sx, sy, sz).

    Returns
    -------
    np.ndarray (bool)
        The dilated mask.
    """
    # Invert the mask to get the distance from the background to the mask
    dist_map = ndimage.distance_transform_edt(
        np.logical_not(mask),
        sampling=spacing
    )

    # Create the dilated mask by thresholding the distance map
    dilated_mask = dist_map <= distance_mm

    return dilated_mask

def apply_pv_rule(l1_primary, l2_vector, margins):
    """
    Applies the P+V rule: Target = (Base_Margin) OR (Vector_Expansion_Shape).

    Parameters
    ----------
    l1_primary : np.ndarray (bool)
        The primary landmark mask.
    l2_vector : np.ndarray (bool)
        The vector landmark mask.
    margins : dict
        Dictionary mapping directions to margins in mm for the vector expansion.

    Returns
    -------
    np.ndarray (bool)
        The target mask.
    """
    # Calculate the base margin
    base_margin = isotropic_dilation(l1_primary, 7.0)

    # Calculate the vector expansion shape
    vector_expansion_shape = create_spherical_anisotropic_margin_mask(l1_primary, margins)

    # Calculate the intersection with the dilated vector landmark
    vector_expansion_shape = np.logical_and(
        vector_expansion_shape,
        isotropic_dilation(l2_vector, 5.0)
    )

    # Return the union of the base margin and the vector expansion shape
    return np.logical_or(base_margin, vector_expansion_shape)
