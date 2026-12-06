"""Deterministic seeded pathological geometry generators across 8 adversarial families."""

from __future__ import annotations

import math

import numpy as np

from tests.fuzz.schema import FuzzCase

FAMILIES: tuple[str, ...] = (
    "collinear_angles",
    "degenerate_dihedrals",
    "cutoff_boundary",
    "huge_unwrapped",
    "cancelling_charges",
    "ewald_exclusions",
    "periodic_translations",
    "extreme_mass_ratios",
)


def _rng_for(family: str, seed: int) -> np.random.Generator:
    if family not in FAMILIES:
        raise ValueError(f"Unknown fuzz family {family!r}; expected one of {FAMILIES}.")
    fam_idx = FAMILIES.index(family)
    ss = np.random.SeedSequence([seed, fam_idx + 1, 0xA705F9])
    return np.random.Generator(np.random.PCG64(ss))


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    q = q * diag
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _place_extra_atoms(
    rng: np.random.Generator,
    existing: list[np.ndarray],
    target_n: int,
    *,
    box: list[float] | None,
    min_dist: float = 0.45,
    span: float = 4.0,
) -> np.ndarray:
    pts = [p.copy() for p in existing]
    for _ in range(target_n - len(pts)):
        placed = False
        for _attempt in range(200):
            if box is not None:
                cand = np.array([rng.uniform(0.0, L) for L in box], dtype=np.float64)
                ok = True
                for p in pts:
                    d = cand - p
                    d -= np.array(box) * np.round(d / np.array(box))
                    if float(np.linalg.norm(d)) < min_dist:
                        ok = False
                        break
            else:
                cand = rng.uniform(-span, span, size=3)
                ok = all(float(np.linalg.norm(cand - p)) >= min_dist for p in pts)
            if ok:
                pts.append(cand)
                placed = True
                break
        if not placed:
            # Deterministic fallback along x-axis if random rejection fills up.
            pts.append(np.array([0.5 + 0.6 * len(pts), 0.25 * len(pts), 0.1], dtype=np.float64))
    return np.vstack(pts).astype(np.float64)


def _gen_collinear_angles(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(4, 13))
    eps_choices = (1e-13, 1e-11, 1e-8, 1e-6, 1e-4, 1e-2)
    eps_val = float(eps_choices[seed % len(eps_choices)])
    near_zero = bool((seed // len(eps_choices)) % 2 == 1)
    periodic = bool((seed // (2 * len(eps_choices))) % 2 == 1)

    r_ij = float(rng.uniform(0.14, 0.35))
    r_jk = float(rng.uniform(0.14, 0.35))
    p1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p0 = np.array([r_ij, 0.0, 0.0], dtype=np.float64)
    if near_zero:
        p2 = np.array([r_jk, eps_val * r_jk, 0.0], dtype=np.float64)
    else:
        p2 = np.array([-r_jk, eps_val * r_jk, 0.0], dtype=np.float64)

    rot = _random_rotation(rng)
    triad = (np.vstack([p0, p1, p2]) @ rot.T) + rng.uniform(-1.0, 1.0, size=3)
    box = [8.0, 8.5, 9.0] if periodic else None
    rc = 2.4 if periodic else None
    if box is not None:
        triad = np.mod(triad, np.array(box))
    pts = _place_extra_atoms(rng, [triad[0], triad[1], triad[2]], n, box=box, min_dist=0.5)

    charges = [float(rng.uniform(-0.6, 0.6)) for _ in range(n)]
    sigmas = [float(rng.uniform(0.25, 0.38)) for _ in range(n)]
    epsilons = [float(rng.uniform(0.05, 0.8)) for _ in range(n)]
    masses = [float(rng.uniform(1.0, 16.0)) for _ in range(n)]

    theta0 = float(rng.uniform(0.5, 2.8))
    k_theta = float(rng.uniform(20.0, 400.0))
    bonds = [(0, 1, r_ij, 1500.0), (1, 2, r_jk, 1500.0)]
    angles = [(0, 1, 2, theta0, k_theta)]
    # Exclude bonded 1-2/1-3 pairs, especially when near_zero brings atoms 0 and 2 close.
    exclusions = [(0, 1), (1, 2), (0, 2)]

    return FuzzCase(
        family="collinear_angles",
        mode="amber",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        masses=masses,
        bonds=bonds,
        angles=angles,
        exclusions=exclusions,
        metadata={
            "eps_angle": eps_val,
            "near_zero": near_zero,
            "periodic": periodic,
        },
    )


def _gen_degenerate_dihedrals(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(4, 13))
    mult_choices = (0, 1, 2, 3, 4, 6)
    mult = int(mult_choices[seed % len(mult_choices)])
    subtype = (seed // len(mult_choices)) % 4
    periodic = bool((seed // (4 * len(mult_choices))) % 2 == 1)

    b_len = float(rng.uniform(0.14, 0.30))
    eps_pool = (0.0, 1e-13, 1e-10, 1e-7, 1e-4, 1e-145, 1e-155)
    eps_val = float(eps_pool[(seed // 3) % len(eps_pool)])

    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p1 = np.array([b_len, 0.0, 0.0], dtype=np.float64)
    if subtype == 0:
        # phi -> 0 (cis) or phi -> pi (trans)
        p2 = np.array([2.0 * b_len, 0.8 * b_len, 0.0], dtype=np.float64)
        sign = 1.0 if seed % 2 == 0 else -1.0
        p3 = np.array([2.0 * b_len + sign * 0.5 * b_len, 0.8 * b_len + sign * 0.6 * b_len, eps_val])
        kind = "phi_0_or_pi"
    elif subtype == 1:
        # b1 // b2 (first two bonds nearly collinear)
        p2 = np.array([2.0 * b_len, eps_val * b_len, 0.0], dtype=np.float64)
        p3 = np.array([2.5 * b_len, b_len, 0.3 * b_len], dtype=np.float64)
        kind = "collinear_b1_b2"
    elif subtype == 2:
        # b2 // b3 (last two bonds nearly collinear)
        p2 = np.array([1.5 * b_len, 0.9 * b_len, 0.0], dtype=np.float64)
        b2 = p2 - p1
        p3 = p2 + b2 + np.array([0.0, 0.0, eps_val * b_len], dtype=np.float64)
        kind = "collinear_b2_b3"
    else:
        # Both adjacent bond pairs near-collinear
        p2 = np.array([2.0 * b_len, eps_val * b_len, 0.0], dtype=np.float64)
        p3 = np.array([3.0 * b_len, 0.0, eps_val * b_len], dtype=np.float64)
        kind = "double_collinear"

    # Keep every 3rd seed axis-aligned so 0.0 and subnormal eps avoid 1e-16 rotation noise.
    box = [9.0, 9.0, 9.0] if periodic else None
    rc = 2.5 if periodic else None
    if seed % 3 == 0:
        quad = np.vstack([p0, p1, p2, p3])
    else:
        rot = _random_rotation(rng)
        quad = (np.vstack([p0, p1, p2, p3]) @ rot.T) + rng.uniform(-1.0, 1.0, size=3)
        if box is not None:
            quad = np.mod(quad, np.array(box))
    pts = _place_extra_atoms(rng, [quad[0], quad[1], quad[2], quad[3]], n, box=box, min_dist=0.5)

    charges = [float(rng.uniform(-0.5, 0.5)) for _ in range(n)]
    sigmas = [float(rng.uniform(0.25, 0.36)) for _ in range(n)]
    epsilons = [float(rng.uniform(0.05, 0.6)) for _ in range(n)]
    masses = [float(rng.uniform(1.0, 14.0)) for _ in range(n)]
    phase = float(rng.choice([0.0, math.pi / 3.0, math.pi / 2.0, math.pi]))
    k_phi = float(rng.uniform(1.0, 30.0))

    return FuzzCase(
        family="degenerate_dihedrals",
        mode="amber",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        masses=masses,
        bonds=[(0, 1, b_len, 1000.0), (1, 2, b_len, 1000.0), (2, 3, b_len, 1000.0)],
        angles=[(0, 1, 2, 1.9, 50.0), (1, 2, 3, 1.9, 50.0)],
        dihedrals=[(0, 1, 2, 3, mult, phase, k_phi)],
        exclusions=[(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)],
        pairs14=[(0, 3)],
        metadata={"subtype": kind, "eps_dihedral": eps_val, "n": mult},
    )


def _gen_cutoff_boundary(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(3, 11))
    mode_choice = ("lj", "amber", "ewald")[seed % 3]
    sub_idx = seed // 3
    deltas = (0.0, 1e-12, 1e-7, 1e-4)
    delta = float(deltas[sub_idx % len(deltas)])
    sign = 1.0 if ((sub_idx // 4) % 2 == 0) else -1.0

    rc = float(rng.uniform(1.8, 2.6))
    r_skin = 0.45
    # Keep box >= 3 * (rc + r_skin + 0.2) so cell_list and verlet NL are always well-formed.
    min_box = 3.0 * (rc + r_skin + 0.2) + 0.5
    box = [float(rng.uniform(min_box, min_box + 3.0)) for _ in range(3)]

    test_rlist = bool(mode_choice == "lj" and ((sub_idx // 8) % 2 == 1))
    target_r = (rc + r_skin + sign * delta) if test_rlist else (rc + sign * delta)

    direction = rng.normal(size=3)
    direction /= float(np.linalg.norm(direction))
    # Place pair (0, 1) straddling periodic boundary on odd seeds.
    p0 = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    p1 = p0 + target_r * direction
    if seed % 2 == 1:
        p1 = p1 + np.array([box[0], -box[1], 0.0], dtype=np.float64)
    pts = _place_extra_atoms(rng, [p0, p1], n, box=box, min_dist=0.95)

    if mode_choice == "lj":
        lj_idx = sub_idx
        shifted = bool(((lj_idx // 2) ^ (lj_idx // 16)) % 2 == 1)
        method = ("verlet", "naive", "verlet", "cell_list", "verlet")[lj_idx % 5]
        v_idx = (lj_idx // 5) * 3 + {0: 0, 2: 1, 4: 2}.get(lj_idx % 5, 0)
        criterion = "top2" if (v_idx % 2 == 0) else "max_disp"
        ref_pos = pts.copy()
        if method == "verlet":
            # Exercise reuse (trigger=0), asymmetric top2-vs-max_disp (1), and dual rebuild (2).
            trigger = (2, 0, 1)[(v_idx // 2) % 3]
            if trigger == 1:
                ref_pos[0, 0] += 0.30  # 2 * 0.30 > r_skin
            elif trigger == 2:
                ref_pos[0, 1] += 0.24
                ref_pos[1, 2] -= 0.24  # top2 sum = 0.48 > r_skin
        return FuzzCase(
            family="cutoff_boundary",
            mode="lj",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            eps=float(rng.uniform(0.5, 2.0)),
            sigma=float(rng.uniform(0.7, 1.0)),
            shifted=shifted,
            r_skin=r_skin,
            delta_round=1e-11,
            ref_positions=ref_pos.tolist(),
            verlet_method=method,
            displacement_criterion=criterion,
            metadata={
                "target": "r_list" if test_rlist else "rc",
                "delta": delta,
                "sign": sign,
                "method": method,
            },
        )

    charges = [float(rng.uniform(-0.8, 0.8)) for _ in range(n)]
    charges[0] = 0.75
    charges[1] = -0.75
    if mode_choice == "amber":
        return FuzzCase(
            family="cutoff_boundary",
            mode="amber",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            charges=charges,
            sigmas=[float(rng.uniform(0.28, 0.36)) for _ in range(n)],
            epsilons=[float(rng.uniform(0.1, 0.6)) for _ in range(n)],
            masses=[12.0 for _ in range(n)],
            metadata={"target": "rc", "delta": delta, "sign": sign},
        )

    # Ewald real-space boundary
    from atoms.ewald import choose_ewald_params

    params = choose_ewald_params(box, rc, tol=5e-4, charges=charges)
    return FuzzCase(
        family="cutoff_boundary",
        mode="ewald",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        charges=charges,
        alpha=params.alpha,
        kmax=params.kmax,
        ewald_tol=5e-4,
        include_background=True,
        include_dipole=False,
        metadata={"target": "rc", "delta": delta, "sign": sign},
    )


def _gen_huge_unwrapped(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(3, 10))
    mode_choice = ("lj", "amber", "ewald", "verlet")[seed % 4]
    box = [float(rng.uniform(8.0, 12.0)) for _ in range(3)]
    rc = 2.2
    base_pts = _place_extra_atoms(rng, [], n, box=box, min_dist=0.95)

    # Mix f32-safe (~1e2..1e3 * L) and extreme (~1e4..1e6 * L) unwrapped shifts.
    f32_safe = bool((seed // 4) % 2 == 0)
    scale = int(rng.integers(100, 900)) if f32_safe else int(rng.integers(10_000, 900_000))
    global_m = rng.integers(-scale, scale + 1, size=3)
    per_atom_m = rng.integers(-scale, scale + 1, size=(n, 3))
    if seed % 2 == 0:
        shifts = global_m[None, :] + per_atom_m
        transform_type = "lattice"
    else:
        shifts = np.broadcast_to(global_m[None, :], (n, 3)).copy()
        transform_type = "global"
    pts = base_pts + shifts * np.array(box)[None, :]

    if mode_choice == "lj":
        method = ("naive", "cell_list", "verlet")[(seed // 4) % 3]
        return FuzzCase(
            family="huge_unwrapped",
            mode="lj",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            eps=1.1,
            sigma=0.9,
            shifted=bool(seed % 2 == 1),
            r_skin=0.4,
            delta_round=1e-10,
            verlet_method=method,
            metadata={
                "f32_safe": f32_safe,
                "scale_L": scale,
                "transform": transform_type,
                "base_positions": base_pts.tolist(),
            },
        )

    charges = [float(rng.uniform(-0.8, 0.8)) for _ in range(n)]
    charges[-1] = -sum(charges[:-1])
    if mode_choice == "amber":
        return FuzzCase(
            family="huge_unwrapped",
            mode="amber",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            charges=charges,
            sigmas=[0.32 for _ in range(n)],
            epsilons=[0.35 for _ in range(n)],
            masses=[12.0 for _ in range(n)],
            metadata={
                "f32_safe": f32_safe,
                "scale_L": scale,
                "transform": transform_type,
                "base_positions": base_pts.tolist(),
            },
        )

    if mode_choice == "ewald":
        from atoms.ewald import choose_ewald_params

        params = choose_ewald_params(box, rc, tol=5e-4, charges=charges)
        return FuzzCase(
            family="huge_unwrapped",
            mode="ewald",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            charges=charges,
            alpha=params.alpha,
            kmax=params.kmax,
            ewald_tol=5e-4,
            exc_pbc=True,
            include_background=True,
            include_dipole=False,
            metadata={
                "f32_safe": f32_safe,
                "scale_L": scale,
                "transform": transform_type,
                "base_positions": base_pts.tolist(),
            },
        )

    vel = rng.normal(0.0, 0.4, size=(n, 3))
    masses = [float(rng.uniform(1.0, 16.0)) for _ in range(n)]
    return FuzzCase(
        family="huge_unwrapped",
        mode="verlet",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        eps=1.0,
        sigma=0.9,
        shifted=True,
        r_skin=0.4,
        delta_round=1e-10,
        masses=masses,
        velocities=vel.tolist(),
        dt=0.001,
        n_steps=int(rng.integers(1, 5)),
        wrap_positions=bool((seed // 8) % 2 == 1),
        verlet_method=("naive", "cell_list", "verlet")[(seed // 4) % 3],
        metadata={
            "f32_safe": f32_safe,
            "scale_L": scale,
            "transform": transform_type,
            "base_positions": base_pts.tolist(),
        },
    )


def _gen_cancelling_charges(seed: int, rng: np.random.Generator) -> FuzzCase:
    n_pairs = int(rng.integers(2, 7))
    n = 2 * n_pairs
    mode_choice = ("ewald", "amber")[seed % 2]
    box = [float(rng.uniform(7.5, 11.0)) for _ in range(3)]
    rc = 2.4

    # Construct close dipole pairs so total charge ~ 0 (0 or +-1e-10) and net dipole is small.
    pts_list: list[np.ndarray] = []
    charges: list[float] = []
    exclusions: list[tuple[int, int]] = []
    for p_idx in range(n_pairs):
        anchor = _place_extra_atoms(rng, pts_list, len(pts_list) + 1, box=box, min_dist=0.9)[-1]
        dvec = rng.normal(size=3)
        dvec = (0.18 / float(np.linalg.norm(dvec))) * dvec
        partner = np.mod(anchor + dvec, np.array(box))
        pts_list.extend([anchor, partner])
        q_mag = float(rng.uniform(10.0, 1000.0))
        charges.extend([q_mag, -q_mag])
        if p_idx % 2 == 0:
            exclusions.append((2 * p_idx, 2 * p_idx + 1))

    # Optional near-zero residual charge (+-1e-10) on half the seeds.
    if (seed // 2) % 2 == 1:
        charges[0] += 1e-10
        charges[-1] -= 2e-10 if (seed // 4) % 2 == 0 else 0.0

    pts = np.vstack(pts_list)
    if mode_choice == "amber":
        return FuzzCase(
            family="cancelling_charges",
            mode="amber",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            charges=charges,
            sigmas=[0.30 for _ in range(n)],
            epsilons=[0.20 for _ in range(n)],
            masses=[12.0 for _ in range(n)],
            exclusions=exclusions,
            metadata={"q_net": float(sum(charges)), "q_abs_sum": float(sum(abs(q) for q in charges))},
        )

    from atoms.ewald import choose_ewald_params

    params = choose_ewald_params(box, rc, tol=5e-4, charges=charges)
    return FuzzCase(
        family="cancelling_charges",
        mode="ewald",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        charges=charges,
        alpha=params.alpha,
        kmax=params.kmax,
        ewald_tol=5e-4,
        exclusions=exclusions,
        exc_pbc=True,
        include_background=True,
        include_dipole=bool((seed // 4) % 2 == 1),
        epsilon_surf=float((1.0, 2.5, 80.0)[(seed // 8) % 3]),
        metadata={
            "q_net": float(sum(charges)),
            "q_abs_sum": float(sum(abs(q) for q in charges)),
            "check_choose_ewald_params": True,
        },
    )


def _gen_ewald_exclusions(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(4, 11))
    box = [float(rng.uniform(7.0, 10.5)) for _ in range(3)]
    rc = 2.2
    pts = _place_extra_atoms(rng, [], n, box=box, min_dist=0.55)

    # Deliberately create non-zero net charge and rich 1-2/1-3/1-4 exclusions.
    charges = [float(rng.uniform(-1.5, 1.8)) for _ in range(n)]
    if abs(sum(charges)) < 0.25:
        charges[0] += 0.8

    exclusions: list[tuple[int, int]] = []
    pairs14: list[tuple[int, int]] = []
    # Chain + hub exclusions with duplicates, reversed order, self pairs, and 1-4 overlap.
    for i in range(n - 1):
        exclusions.append((i, i + 1))
        if i + 2 < n:
            exclusions.append((i + 2, i))  # reversed 1-3
        if i + 3 < n:
            pairs14.append((i, i + 3))
    if n >= 4:
        exclusions.append((0, 0))  # self-exclusion (must be ignored)
        exclusions.append((1, 0))  # duplicate reversed
        pairs14.append((3, 0))  # duplicate reversed 1-4
        pairs14.append((0, 2))  # overlap with exclusion (exclusion must win)

    # Tiny-r / coincident excluded pair (0, 1) on subset of seeds.
    tiny_r = (seed % 4 == 0)
    coincident = (seed % 12 == 0)
    if coincident:
        pts[1] = pts[0].copy()
    elif tiny_r:
        pts[1] = pts[0] + np.array([1e-4, -1e-4, 5e-5], dtype=np.float64)

    exc_pbc = bool((seed // 2) % 2 == 1)
    # Force (0, 1) to straddle periodic boundary on some seeds so exc_pbc False vs True differs.
    if not coincident and not tiny_r and (seed % 3 == 0):
        pts[1] = pts[0] + np.array([box[0] - 0.15, 0.05, 0.0], dtype=np.float64)

    include_background = bool((seed // 4) % 2 == 1)
    include_dipole = bool((seed // 8) % 2 == 1)
    epsilon_surf = float((1.0, 2.5, 80.0)[(seed // 16) % 3])
    k_mode = "sphere" if ((seed // 32) % 2 == 1) else "box"

    from atoms.ewald import choose_ewald_params

    params = choose_ewald_params(box, rc, tol=5e-4, charges=charges)
    n_sq_max = sum(k * k for k in params.kmax) if k_mode == "sphere" else None

    return FuzzCase(
        family="ewald_exclusions",
        mode="ewald",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        charges=charges,
        alpha=params.alpha,
        kmax=params.kmax,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        ewald_tol=5e-4,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=epsilon_surf,
        metadata={
            "tiny_r": tiny_r,
            "coincident": coincident,
        },
    )


def _gen_periodic_translations(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(3, 10))
    mode_choice = ("lj", "amber", "ewald")[seed % 3]
    transform_type = "global" if ((seed // 3) % 2 == 0) else "lattice"
    lj_method = ("naive", "cell_list", "verlet")[(seed // 3) % 3]
    non_periodic_lj = bool(
        mode_choice == "lj"
        and transform_type == "global"
        and lj_method == "naive"
        and (seed // 18) % 2 == 0
    )
    box: list[float] | None = (
        None if non_periodic_lj else [float(rng.uniform(7.5, 11.5)) for _ in range(3)]
    )
    rc = 2.3
    base_pts = _place_extra_atoms(rng, [], n, box=box, min_dist=0.75, span=3.0)

    if transform_type == "global":
        span_t = 2.0 if non_periodic_lj else 30.0
        t = rng.uniform(-span_t, span_t, size=3)
        pts = base_pts + t[None, :]
    else:
        assert box is not None
        m = rng.integers(-6, 7, size=(n, 3))
        pts = base_pts + m * np.array(box)[None, :]

    if mode_choice == "lj":
        return FuzzCase(
            family="periodic_translations",
            mode="lj",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            eps=1.2,
            sigma=0.85,
            shifted=bool(seed % 2 == 1),
            r_skin=0.4,
            delta_round=1e-10,
            verlet_method=lj_method,
            metadata={"transform": transform_type, "base_positions": base_pts.tolist()},
        )

    charges = [float(rng.uniform(-0.8, 0.8)) for _ in range(n)]
    if seed % 4 != 0:
        charges[-1] = -sum(charges[:-1])
    if mode_choice == "amber":
        bonds = [(0, 1, float(np.linalg.norm(base_pts[1] - base_pts[0])), 400.0)]
        exclusions = [(0, 1)]
        return FuzzCase(
            family="periodic_translations",
            mode="amber",
            seed=seed,
            positions=pts.tolist(),
            box=box,
            rc=rc,
            charges=charges,
            sigmas=[0.31 for _ in range(n)],
            epsilons=[0.25 for _ in range(n)],
            masses=[12.0 for _ in range(n)],
            bonds=bonds,
            exclusions=exclusions,
            metadata={"transform": transform_type, "base_positions": base_pts.tolist()},
        )

    from atoms.ewald import choose_ewald_params

    params = choose_ewald_params(box, rc, tol=5e-4, charges=charges)
    exc_pbc = bool((seed // 6) % 2 == 1)
    include_dipole = bool((seed // 12) % 2 == 1)
    return FuzzCase(
        family="periodic_translations",
        mode="ewald",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        charges=charges,
        alpha=params.alpha,
        kmax=params.kmax,
        ewald_tol=5e-4,
        exclusions=[(0, 1)],
        exc_pbc=exc_pbc,
        include_background=True,
        include_dipole=include_dipole,
        metadata={"transform": transform_type, "base_positions": base_pts.tolist()},
    )


def _gen_extreme_mass_ratios(seed: int, rng: np.random.Generator) -> FuzzCase:
    n = int(rng.integers(3, 10))
    box = [float(rng.uniform(8.5, 12.0)) for _ in range(3)]
    rc = 2.4
    pts = _place_extra_atoms(rng, [], n, box=box, min_dist=1.05)

    # Mass ratio in [1e3, 1e5].
    light = float(rng.choice([0.01, 0.05, 0.1, 1.0]))
    ratio = float(rng.uniform(1e3, 1e5))
    masses = [float(rng.uniform(1.0, 20.0)) for _ in range(n)]
    masses[0] = light
    masses[1] = light * ratio

    vel = rng.normal(0.0, 0.25, size=(n, 3))
    # Keep light atom fast enough to exercise dynamics without overlapping in dt.
    vel[0] *= 2.0
    dt = float((0.0005, 0.001, 0.002)[seed % 3])
    n_steps = int(rng.integers(1, 11))
    wrap_pos = bool((seed // 3) % 2 == 1)
    method = ("naive", "cell_list", "verlet")[(seed // 3) % 3]
    criterion = "top2" if ((seed // 18) % 2 == 1) else "max_disp"

    return FuzzCase(
        family="extreme_mass_ratios",
        mode="verlet",
        seed=seed,
        positions=pts.tolist(),
        box=box,
        rc=rc,
        eps=float(rng.uniform(0.5, 1.5)),
        sigma=0.9,
        shifted=bool(seed % 2 == 0),
        r_skin=0.45,
        delta_round=1e-11,
        masses=masses,
        velocities=vel.tolist(),
        dt=dt,
        n_steps=n_steps,
        wrap_positions=wrap_pos,
        verlet_method=method,
        displacement_criterion=criterion,
        metadata={"mass_ratio": max(masses) / min(masses)},
    )


_GENERATORS = {
    "collinear_angles": _gen_collinear_angles,
    "degenerate_dihedrals": _gen_degenerate_dihedrals,
    "cutoff_boundary": _gen_cutoff_boundary,
    "huge_unwrapped": _gen_huge_unwrapped,
    "cancelling_charges": _gen_cancelling_charges,
    "ewald_exclusions": _gen_ewald_exclusions,
    "periodic_translations": _gen_periodic_translations,
    "extreme_mass_ratios": _gen_extreme_mass_ratios,
}


def generate_case(family: str, seed: int) -> FuzzCase:
    """Deterministically generate one adversarial `FuzzCase` for `(family, seed)`."""
    rng = _rng_for(family, seed)
    return _GENERATORS[family](seed, rng)
