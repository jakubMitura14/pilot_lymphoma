import numpy as np

def z_plane_mask(z_landmark_mask):
    """
    Finds the z_min and z_max (slice) coordinates of the Z_Landmark_Mask
    and returns a binary mask that is True for all voxels (z, y, x) where
    z_min <= z <= z_max, and False otherwise.

    Parameters
    ----------
    z_landmark_mask : np.ndarray (bool)
        The 3D binary boolean mask.

    Returns
    -------
    np.ndarray (bool)
        The z-plane mask.
    """
    z_indices = np.where(z_landmark_mask)[0]
    if len(z_indices) == 0:
        return np.zeros_like(z_landmark_mask, dtype=bool)

    z_min = np.min(z_indices)
    z_max = np.max(z_indices)

    mask = np.zeros_like(z_landmark_mask, dtype=bool)
    mask[z_min:z_max+1, :, :] = True

    return mask

def apply_z_plus_i_rule(margin1, margin2, z_landmark_mask):
    """
    Applies the Z+I rule: Target = (Margin_1) AND (Margin_2) AND (Z_Plane_Mask).

    Parameters
    ----------
    margin1 : np.ndarray (bool)
        The first margin mask.
    margin2 : np.ndarray (bool)
        The second margin mask.
    z_landmark_mask : np.ndarray (bool)
        The z-landmark mask.

    Returns
    -------
    np.ndarray (bool)
        The target mask.
    """
    z_mask = z_plane_mask(z_landmark_mask)

    return np.logical_and(margin1, np.logical_and(margin2, z_mask))
