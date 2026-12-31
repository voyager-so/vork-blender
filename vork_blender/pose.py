# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid orientation and Z-up to Y-up coordinate basis for Blender export."""


def basis_matrix(size=3):
    """Blender Z-up to vork Y-up change-of-basis matrix (3x3 or 4x4)."""
    from mathutils import Matrix
    if size == 4:
        return Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
    if size == 3:
        return Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
    raise ValueError(f'unsupported basis matrix size {size}')


def z_up_to_y_up(v):
    """Convert a Blender Z-up 3-vector to a vork Y-up [x, y, z] list."""
    return [v.x, v.z, -v.y]


def rotation(matrix, *, area=False):
    # A planar emitter's local Z scale is irrelevant to its emitting surface.
    # Blender quaternion conversion needs three nonzero axes; restore the plane
    # normal from surviving X/Y axes before removing scale.
    if area and matrix.col[2].to_3d().length_squared == 0:
        normal = matrix.col[0].to_3d().cross(matrix.col[1].to_3d())
        if normal.length_squared > 0:
            matrix = matrix.copy()
            normal.normalize()
            matrix.col[2] = (*normal, 0.)
    return matrix.decompose()[1]
