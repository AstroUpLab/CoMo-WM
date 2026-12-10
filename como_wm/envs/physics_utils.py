"""Pure-JAX SE(3)/SO(3) Lie-group utilities and exact rigid-body momentum diagnostics.

All quaternions follow MuJoCo's (w, x, y, z) convention.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp


def quat_normalize(q: jax.Array, eps: float = 1e-8) -> jax.Array:
    """Normalize (w, x, y, z) quaternion(s)."""
    return q / jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), eps)


def quat_conj(q: jax.Array) -> jax.Array:
    """Conjugate (inverse for unit quaternion) in (w, x, y, z) format."""
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_mul(q1: jax.Array, q2: jax.Array) -> jax.Array:
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = jnp.split(q1, 4, axis=-1)
    w2, x2, y2, z2 = jnp.split(q2, 4, axis=-1)
    return jnp.concatenate(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_to_rotmat(q: jax.Array) -> jax.Array:
    """Convert unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = jnp.stack([r00, r01, r02], axis=-1)
    row1 = jnp.stack([r10, r11, r12], axis=-1)
    row2 = jnp.stack([r20, r21, r22], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def rotmat_to_6d(R: jax.Array) -> jax.Array:
    """Continuous 6D rotation representation (first two columns of R)."""
    return jnp.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_rotmat(r6: jax.Array, eps: float = 1e-8) -> jax.Array:
    """Gram-Schmidt projection from 6D representation back to SO(3)."""
    a1 = r6[..., :3]
    a2 = r6[..., 3:6]
    b1 = a1 / jnp.maximum(jnp.linalg.norm(a1, axis=-1, keepdims=True), eps)
    proj = jnp.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / jnp.maximum(jnp.linalg.norm(b2, axis=-1, keepdims=True), eps)
    b3 = jnp.cross(b1, b2)
    return jnp.stack([b1, b2, b3], axis=-1)


def skew(v: jax.Array) -> jax.Array:
    """Convert 3-vector(s) to 3x3 skew-symmetric matrix [v]_x."""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    z = jnp.zeros_like(vx)
    row0 = jnp.stack([z, -vz, vy], axis=-1)
    row1 = jnp.stack([vz, z, -vx], axis=-1)
    row2 = jnp.stack([-vy, vx, z], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def so3_exp(omega: jax.Array, eps: float = 1e-7) -> jax.Array:
    """Rodrigues exponential map so(3) -> SO(3)."""
    theta_sq = jnp.sum(omega * omega, axis=-1, keepdims=True)
    theta = jnp.sqrt(jnp.maximum(theta_sq, eps * eps))
    small = theta_sq < (eps * eps)

    A = jnp.where(small, 1.0 - theta_sq / 6.0, jnp.sin(theta) / theta)[..., None]
    B = jnp.where(small, 0.5 - theta_sq / 24.0, (1.0 - jnp.cos(theta)) / jnp.maximum(theta_sq, eps * eps))[..., None]

    K = skew(omega)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=omega.dtype), K.shape)
    return eye + A * K + B * (K @ K)


def so3_log(R: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Logarithmic map SO(3) -> so(3) (axis-angle vector)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = jnp.clip(0.5 * (trace - 1.0), -1.0 + eps, 1.0 - eps)
    theta = jnp.arccos(cos_theta)

    vee = 0.5 * jnp.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        axis=-1,
    )
    small = theta < 1e-4
    scale = jnp.where(small, 1.0 + (theta * theta) / 6.0, theta / jnp.maximum(jnp.sin(theta), eps))
    return vee * scale[..., None]


def rot_error_angle(R1: jax.Array, R2: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Geodesic angle (radians) between two rotation matrices on SO(3)."""
    R_rel = jnp.swapaxes(R1, -1, -2) @ R2
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_theta = jnp.clip(0.5 * (trace - 1.0), -1.0 + eps, 1.0 - eps)
    return jnp.arccos(cos_theta)


def quat_from_axis_angle(axis: jax.Array, angle: jax.Array) -> jax.Array:
    """Construct unit quaternion (w, x, y, z) from unit axis and scalar angle."""
    axis = axis / jnp.maximum(jnp.linalg.norm(axis, axis=-1, keepdims=True), 1e-8)
    half = 0.5 * angle[..., None]
    return jnp.concatenate([jnp.cos(half), axis * jnp.sin(half)], axis=-1)


def compute_body_group_momentum(
    xipos: jax.Array,
    ximat: jax.Array,
    cvel: jax.Array,
    subtree_com: jax.Array,
    body_mass: jax.Array,
    body_inertia: jax.Array,
    body_rootid: jax.Array,
    body_ids: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Compute exact world-frame linear momentum P and angular momentum L (about world origin).

    Uses MuJoCo's exact spatial velocity convention:
      cvel[i] = [omega_world (3), v_at_subtree_com (3)]
      v_com[i] = cvel[i, 3:6] + omega_world[i] x (xipos[i] - subtree_com[rootid[i]])
      I_world[i] = ximat[i] @ diag(body_inertia[i]) @ ximat[i].T
      P = sum_i m_i * v_com[i]
      L_origin = sum_i (I_world[i] @ omega_i + m_i * (xipos[i] x v_com[i]))
    """
    r_i = xipos[body_ids]  # (B, 3)
    R_i = ximat[body_ids]  # (B, 3, 3)
    omega_i = cvel[body_ids, :3]  # (B, 3)
    v_sub_i = cvel[body_ids, 3:6]  # (B, 3)
    root_ids = body_rootid[body_ids]
    r_sub_i = subtree_com[root_ids]  # (B, 3)

    v_i = v_sub_i + jnp.cross(omega_i, r_i - r_sub_i)  # (B, 3)
    m_i = body_mass[body_ids]  # (B,)
    I_diag_i = body_inertia[body_ids]  # (B, 3)

    # Rotate body principal inertia to world frame: I_world @ omega = R @ (I_diag * (R^T @ omega))
    omega_body = jnp.einsum("bij,bi->bj", R_i, omega_i)
    L_spin_body = I_diag_i * omega_body
    L_spin_world = jnp.einsum("bij,bj->bi", R_i, L_spin_body)

    p_i = m_i[:, None] * v_i
    L_orb_i = jnp.cross(r_i, p_i)

    P_total = jnp.sum(p_i, axis=0)
    L_total = jnp.sum(L_spin_world + L_orb_i, axis=0)
    return P_total, L_total


def _rot_x(a: jax.Array) -> jax.Array:
    c, s = jnp.cos(a), jnp.sin(a)
    z, o = jnp.zeros_like(a), jnp.ones_like(a)
    r0 = jnp.stack([o, z, z], axis=-1)
    r1 = jnp.stack([z, c, -s], axis=-1)
    r2 = jnp.stack([z, s, c], axis=-1)
    return jnp.stack([r0, r1, r2], axis=-2)


def _rot_y(a: jax.Array) -> jax.Array:
    c, s = jnp.cos(a), jnp.sin(a)
    z, o = jnp.zeros_like(a), jnp.ones_like(a)
    r0 = jnp.stack([c, z, s], axis=-1)
    r1 = jnp.stack([z, o, z], axis=-1)
    r2 = jnp.stack([-s, z, c], axis=-1)
    return jnp.stack([r0, r1, r2], axis=-2)


def _rot_z(a: jax.Array) -> jax.Array:
    c, s = jnp.cos(a), jnp.sin(a)
    z, o = jnp.zeros_like(a), jnp.ones_like(a)
    r0 = jnp.stack([c, -s, z], axis=-1)
    r1 = jnp.stack([s, c, z], axis=-1)
    r2 = jnp.stack([z, z, o], axis=-1)
    return jnp.stack([r0, r1, r2], axis=-2)


def fk_ee_in_base(q_arm: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Exact analytical pure-JAX forward kinematics of ee_site in satellite base frame F_b.

    Matches como_wm/assets/space_capture.xml to machine precision (<1e-6).
    Chain:
      base -> (0.35,0,0) Rz(q0) -> (0.09,0,0) Ry(q1) -> (0.12,0,0) Rx(q2)
           -> (0.34,0,0) Ry(q3) -> (0.32,0,0) Rx(q4) -> (0.12,0,0) Ry(q5)
           -> (0.10,0,0) Rz(q6) -> ee_site (0.11,0,0)
    Args:
        q_arm: (..., 7) or (..., 9) joint angles (first 7 used).
    Returns:
        p_ee_b: (..., 3) ee_site position in base frame
        R_ee_b: (..., 3, 3) ee_site orientation in base frame
    """
    dtype = q_arm.dtype
    batch = q_arm.shape[:-1]

    def _x_vec(val: float) -> jax.Array:
        return jnp.broadcast_to(jnp.array([val, 0.0, 0.0], dtype=dtype), batch + (3,))

    p = _x_vec(0.35)
    R = _rot_z(q_arm[..., 0])

    for offset, rot_fn, idx in [
        (0.09, _rot_y, 1),
        (0.12, _rot_x, 2),
        (0.34, _rot_y, 3),
        (0.32, _rot_x, 4),
        (0.12, _rot_y, 5),
        (0.10, _rot_z, 6),
    ]:
        p = p + jnp.einsum("...ij,...j->...i", R, _x_vec(offset))
        R = jnp.einsum("...ij,...jk->...ik", R, rot_fn(q_arm[..., idx]))

    p = p + jnp.einsum("...ij,...j->...i", R, _x_vec(0.11))
    return p, R


def target_grasp_site_in_world(p_o: jax.Array, R_o: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Exact target_grasp_site pose in world frame (offset [-0.155, 0, 0] in target CoM frame)."""
    offset = jnp.array([-0.155, 0.0, 0.0], dtype=p_o.dtype)
    p_tg = p_o + jnp.einsum("...ij,j->...i", R_o, offset)
    return p_tg, R_o


def fk_ee_in_base_kinova(q_arm: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Exact analytical pure-JAX forward kinematics of ee_site for Official Kinova Gen3 7-DoF arm.

    Matches como_wm/assets/space_capture_kinova.xml to <1e-6 across all joint angles.
    Every Kinova joint rotates around local +Z after the body's fixed (pos, quat) transform.
    """
    dtype = q_arm.dtype
    batch = q_arm.shape[:-1]
    s2 = 0.7071067811865476

    def _q2r(w: float, x: float, y: float, z: float) -> jax.Array:
        return quat_to_rotmat(jnp.array([w, x, y, z], dtype=dtype))

    # Fixed mounting: sat_base -> kinova_base_link
    p = jnp.broadcast_to(jnp.array([0.35, 0.0, 0.0], dtype=dtype), batch + (3,))
    R = jnp.broadcast_to(_q2r(s2, 0.0, s2, 0.0), batch + (3, 3))

    # 7 Kinova Gen3 links (exact MuJoCo Menagerie CAD offsets & frame quaternions)
    kinova_chain = [
        ((0.0, 0.0, 0.15643), (0.0, 1.0, 0.0, 0.0), 0),
        ((0.0, 0.005375, -0.12838), (s2, s2, 0.0, 0.0), 1),
        ((0.0, -0.21038, -0.006375), (s2, -s2, 0.0, 0.0), 2),
        ((0.0, 0.006375, -0.21038), (s2, s2, 0.0, 0.0), 3),
        ((0.0, -0.20843, -0.006375), (s2, -s2, 0.0, 0.0), 4),
        ((0.0, 0.00017505, -0.10593), (s2, s2, 0.0, 0.0), 5),
        ((0.0, -0.10593, -0.00017505), (s2, -s2, 0.0, 0.0), 6),
    ]
    for pos_off, q_off, j_idx in kinova_chain:
        t_vec = jnp.array(pos_off, dtype=dtype)
        R_off = _q2r(*q_off)
        p = p + jnp.einsum("...ij,j->...i", R, t_vec)
        R = jnp.einsum("...ij,jk->...ik", R, R_off)
        R = jnp.einsum("...ij,...jk->...ik", R, _rot_z(q_arm[..., j_idx]))

    # bracelet_link -> ee_palm -> ee_site
    p = p + jnp.einsum("...ij,j->...i", R, jnp.array([0.0, 0.0, -0.061525], dtype=dtype))
    R = jnp.einsum("...ij,jk->...ik", R, _q2r(0.0, s2, 0.0, -s2))
    p = p + jnp.einsum("...ij,j->...i", R, jnp.array([0.11, 0.0, 0.0], dtype=dtype))
    return p, R


def get_fk_fn(fk_mode: str = "space"):
    """Return exact pure-JAX EE forward-kinematics function for 'space' or 'kinova' arm."""
    if fk_mode == "kinova":
        return fk_ee_in_base_kinova
    return fk_ee_in_base


