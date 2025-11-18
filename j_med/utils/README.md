# Medical Image Masking Rules

This utility provides a set of functions for generating and manipulating 3D binary masks in medical imaging.

## Anisotropic Margin (AM)

This rule generates an anisotropic margin around a 3D binary mask. Two different methods are provided:

### `create_spherical_anisotropic_margin_mask`

This function generates a directional expansion (margin) from a 3D binary mask using spherical coordinate filtering of the Euclidean Distance Transform (EDT) vector field.

### `create_box_anisotropic_margin_mask`

This function generates a directional expansion (margin) from a 3D binary mask using an axis-aligned box filter.

## Z+I Rule

The `apply_z_plus_i_rule` function applies the Z+I rule: `Target = (Margin_1) AND (Margin_2) AND (Z_Plane_Mask)`.

## P+V Rule

The `apply_pv_rule` function applies the P+V rule: `Target = (Base_Margin) OR (Vector_Expansion_Shape)`.

## Volumetric Boundary (VB) Rule

The `apply_volumetric_boundary_rule` function applies the Volumetric Boundary (VB) rule, which is a Boolean AND of multiple directional "half-space" masks.
