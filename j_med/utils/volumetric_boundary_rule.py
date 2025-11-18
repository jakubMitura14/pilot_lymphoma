import numpy as np

def mask_anterior_to(landmark_mask):
    """
    Returns a mask of all voxels anterior to the landmark.
    """
    z_indices, y_indices, x_indices = np.where(landmark_mask)
    if len(y_indices) == 0:
        return np.zeros_like(landmark_mask, dtype=bool)
    max_y = np.max(y_indices)
    mask = np.zeros_like(landmark_mask, dtype=bool)
    mask[:, max_y:, :] = True
    return mask

def mask_posterior_to(landmark_mask):
    """
    Returns a mask of all voxels posterior to the landmark.
    """
    z_indices, y_indices, x_indices = np.where(landmark_mask)
    if len(y_indices) == 0:
        return np.zeros_like(landmark_mask, dtype=bool)
    min_y = np.min(y_indices)
    mask = np.zeros_like(landmark_mask, dtype=bool)
    mask[:, :min_y+1, :] = True
    return mask

def mask_superior_to(landmark_mask):
    """
    Returns a mask of all voxels superior to the landmark.
    """
    z_indices, y_indices, x_indices = np.where(landmark_mask)
    if len(z_indices) == 0:
        return np.zeros_like(landmark_mask, dtype=bool)
    max_z = np.max(z_indices)
    mask = np.zeros_like(landmark_mask, dtype=bool)
    mask[max_z:, :, :] = True
    return mask

def mask_inferior_to(landmark_mask):
    """
    Returns a mask of all voxels inferior to the landmark.
    """
    z_indices, y_indices, x_indices = np.where(landmark_mask)
    if len(z_indices) == 0:
        return np.zeros_like(landmark_mask, dtype=bool)
    min_z = np.min(z_indices)
    mask = np.zeros_like(landmark_mask, dtype=bool)
    mask[:min_z+1, :, :] = True
    return mask

def mask_medial_to(landmark_mask):
    """
    Returns a mask of all voxels medial to the landmark.
    """
    z_indices, y_indices, x_indices = np.where(landmark_mask)
    if len(x_indices) == 0:
        return np.zeros_like(landmark_mask, dtype=bool)

    # If the landmark is on the right side, medial is to the left
    if np.mean(x_indices) > landmark_mask.shape[2] / 2:
        min_x = np.min(x_indices)
        mask = np.zeros_like(landmark_mask, dtype=bool)
        mask[:, :, :min_x+1] = True
    # If the landmark is on the left side, medial is to the right
    else:
        max_x = np.max(x_indices)
        mask = np.zeros_like(landmark_mask, dtype=bool)
        mask[:, :, max_x:] = True
    return mask

def mask_lateral_to(landmark_mask):
    """
    Returns a mask of all voxels lateral to the landmark.
    """
    z_indices, y_indices, x_indices = np.where(landmark_mask)
    if len(x_indices) == 0:
        return np.zeros_like(landmark_mask, dtype=bool)

    # If the landmark is on the right side, lateral is to the right
    if np.mean(x_indices) > landmark_mask.shape[2] / 2:
        max_x = np.max(x_indices)
        mask = np.zeros_like(landmark_mask, dtype=bool)
        mask[:, :, max_x:] = True
    # If the landmark is on the left side, lateral is to the left
    else:
        min_x = np.min(x_indices)
        mask = np.zeros_like(landmark_mask, dtype=bool)
        mask[:, :, :min_x+1] = True
    return mask

def apply_volumetric_boundary_rule(landmarks):
    """
    Applies the Volumetric Boundary (VB) rule.

    Parameters
    ----------
    landmarks : dict
        A dictionary of landmark masks. Keys are the landmark names (e.g.,
        'L_Posterior', 'L_Anterior', etc.), and values are the 3D binary
        boolean masks.

    Returns
    -------
    np.ndarray (bool)
        The target mask.
    """
    target_mask = np.ones_like(landmarks[list(landmarks.keys())[0]], dtype=bool)

    if 'L_Posterior' in landmarks:
        target_mask = np.logical_and(target_mask, mask_anterior_to(landmarks['L_Posterior']))
    if 'L_Anterior' in landmarks:
        target_mask = np.logical_and(target_mask, mask_posterior_to(landmarks['L_Anterior']))
    if 'L_Lateral' in landmarks:
        target_mask = np.logical_and(target_mask, mask_medial_to(landmarks['L_Lateral']))
    if 'L_Medial' in landmarks:
        target_mask = np.logical_and(target_mask, mask_lateral_to(landmarks['L_Medial']))
    if 'L_Superior' in landmarks:
        target_mask = np.logical_and(target_mask, mask_inferior_to(landmarks['L_Superior']))
    if 'L_Inferior' in landmarks:
        target_mask = np.logical_and(target_mask, mask_superior_to(landmarks['L_Inferior']))

    return target_mask
