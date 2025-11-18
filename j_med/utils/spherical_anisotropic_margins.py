import numpy as np
from scipy import ndimage
import warnings

def create_spherical_anisotropic_margin_mask(base_mask, margins, spacing=(1.0, 1.0, 1.0)):
    """
    Generates a directional expansion (margin) from a 3D binary mask using
    spherical coordinate filtering of the Euclidean Distance Transform vector field.

    Parameters
    ----------
    base_mask : np.ndarray (bool)
        The 3D binary boolean mask (True = object, False = background).
        Assumed orientation is RAS+ (Right, Anterior, Superior).
    margins : dict
        Dictionary mapping directions to margins in mm.
        Keys: 'anterior', 'posterior', 'right', 'left', 'superior', 'inferior',
        'anterolateral', 'anteromedial', etc.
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

    # 1. Compute Euclidean Distance Transform on the INVERTED mask.
    # We want distance from background voxels to the nearest foreground voxel.
    # indices returns the index of the nearest foreground pixel for every pixel.
    dist_map, nearest_indices = ndimage.distance_transform_edt(
        np.logical_not(input_mask),
        sampling=spacing,
        return_distances=True,
        return_indices=True
    )

    # 2. Generate Displacement Vector Field (Physical Coordinates)
    # Create a grid of coordinates for the current image
    grid_indices = np.indices(input_mask.shape)

    # Calculate vector pointing FROM the nearest mask voxel TO the current background voxel.
    # Vector = Current_Pos - Nearest_Mask_Pos
    # We reshape spacing to broadcast: (3, 1, 1, 1) * (3, D, H, W)
    spacing_arr = np.array(spacing).reshape(3, 1, 1, 1)
    displacement_vectors = (grid_indices - nearest_indices) * spacing_arr

    # Extract components (assuming RAS: 0=Sup/Inf(Z), 1=Ant/Post(Y), 2=Right/Left(X))
    v_z = displacement_vectors[0]
    v_y = displacement_vectors[1]
    v_x = displacement_vectors[2]

    # 3. Convert to Spherical Coordinates (Azimuth and Elevation)
    # Azimuth (Theta): Angle in the XY plane. Range (-pi, pi]
    # 0 = +X (Right), pi/2 = +Y (Anterior), +/-pi = -X (Left), -pi/2 = -Y (Posterior)
    azimuth = np.arctan2(v_y, v_x)

    # Elevation (Phi): Angle from the XY plane. Range [-pi/2, pi/2]
    # pi/2 = +Z (Superior), -pi/2 = -Z (Inferior)
    xy_magnitude = np.sqrt(v_x**2 + v_y**2)
    elevation = np.arctan2(v_z, xy_magnitude)

    # Initialize the final mask with the original mask
    final_mask = input_mask.copy()

    # 4. Direction Parsing and Masking
    # Helper to normalize angles to [0, 2pi] for easier range checking if needed,
    # but arctan2 standard range is usually sufficient.

    for direction, margin_mm in margins.items():
        if margin_mm <= 0:
            continue

        # Create basic distance mask for this margin
        dist_mask = (dist_map <= margin_mm) & (dist_map > 0)

        # Directional Logic Filters
        # We initialize a directional_filter as False (no directions)
        # and add to it based on the keywords.

        az_mask = np.zeros_like(dist_map, dtype=bool)
        az_mask_set = False
        el_mask = np.zeros_like(dist_map, dtype=bool)
        el_mask_set = False

        norm_dir = direction.lower().replace("-", "").replace("_", "")

        # --- Azimuth Logic (X-Y Plane) ---
        has_anterior = 'anterior' in norm_dir
        has_posterior = 'posterior' in norm_dir
        has_right = 'right' in norm_dir
        has_left = 'left' in norm_dir

        # Combined directions create quadrants
        if has_anterior and has_right:
            az_mask = (azimuth >= 0) & (azimuth <= np.pi / 2)
            az_mask_set = True
        elif has_anterior and has_left:
            az_mask = (azimuth >= np.pi / 2) & (azimuth <= np.pi)
            az_mask_set = True
        elif has_posterior and has_right:
            az_mask = (azimuth <= 0) & (azimuth >= -np.pi / 2)
            az_mask_set = True
        elif has_posterior and has_left:
            az_mask = (azimuth <= -np.pi / 2) & (azimuth >= -np.pi)
            az_mask_set = True

        # Handle single cardinal directions
        elif has_anterior:
            az_mask = (azimuth >= np.pi/4) & (azimuth <= 3*np.pi/4)
            az_mask_set = True
        elif has_posterior:
            az_mask = (azimuth >= -3*np.pi/4) & (azimuth <= -np.pi/4)
            az_mask_set = True
        elif has_right:
            az_mask = (np.abs(azimuth) <= np.pi/4)
            az_mask_set = True
        elif has_left:
            az_mask = (np.abs(azimuth) >= 3*np.pi/4)
            az_mask_set = True

        if 'anterolateral' in norm_dir:
            if 'right' in norm_dir:
                az_mask = (azimuth >= 0) & (azimuth <= np.pi / 2)
            elif 'left' in norm_dir:
                az_mask = (azimuth >= np.pi / 2) & (azimuth <= np.pi)
            else:
                az_mask = (azimuth >= 0) & (azimuth <= np.pi / 2) # Default to right
            az_mask_set = True

        if not az_mask_set:
            # For purely elevation-based directions like "superior"
            az_mask = np.ones_like(dist_map, dtype=bool)

        # --- Elevation Logic (Z Axis) ---

        if 'superior' in norm_dir:
            # Angle > 45 degrees up
            el_mask = np.logical_or(el_mask, (elevation >= np.pi/4))
            el_mask_set = True
        if 'inferior' in norm_dir:
            # Angle < -45 degrees down
            el_mask = np.logical_or(el_mask, (elevation <= -np.pi/4))
            el_mask_set = True

        if not el_mask_set:
            # If purely planar (e.g. "anterior"), restrict elevation to prevent
            # "spilling" onto the top/bottom caps?
            # Usually, "Anterior" means Anterior wedge, regardless of Z (orange slice).
            # So we leave el_mask as True (all elevations valid within the azimuth wedge).
            el_mask = np.ones_like(dist_map, dtype=bool)

        # Combine logic
        # The voxel must be within distance, AND within the angular sector
        directional_expansion = dist_mask & az_mask & el_mask

        # Accumulate into final mask
        final_mask = np.logical_or(final_mask, directional_expansion)

    return final_mask
