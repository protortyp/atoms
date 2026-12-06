"""Cross-engine differential adapters, external probes, and discrepancy triage."""

from __future__ import annotations

import math
import shutil
from functools import lru_cache
from typing import Any

import numpy as np
import openmm as mm
import warp as wp
from openmm import unit

from atoms import oracle
from atoms.ewald import (
    choose_ewald_params,
    ewald_choose_parameters,
    ewald_energy_forces,
    ewald_forces_autodiff,
)
from atoms.forcefield import AmberSystem, amber_energy_forces, amber_forces_autodiff
from atoms.integrator import verlet_step as warp_verlet_step
from atoms.lj import lj_energy_forces, lj_energy_forces_wp, lj_forces_autodiff, lj_lrc
from atoms.neighbor_list import build_verlet_neighbor_list_wp, certified_delta_round
from atoms.pbc import (
    min_image_displacements,
    resolve_dtype,
    validate_positions_array,
    wrap_positions,
)
from tests.fuzz.schema import Discrepancy, DiscrepancyClass, EngineResult, FuzzCase


def probe_external_engines() -> dict[str, str | None]:
    """Probe PATH for optional LAMMPS (`lmp`) and GROMACS (`gmx`) binaries."""
    return {
        "lammps": shutil.which("lmp") or shutil.which("lmp_serial") or shutil.which("lmp_mpi"),
        "gromacs": shutil.which("gmx") or shutil.which("gmx_mpi"),
    }


@lru_cache(maxsize=1)
def opencl_available() -> bool:
    """Return True if OpenMM OpenCL platform is available and compiles a minimal kernel."""
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    if "OpenCL" not in names:
        return False
    try:
        sys = mm.System()
        sys.addParticle(1.0)
        sys.addParticle(1.0)
        nb = mm.NonbondedForce()
        nb.addParticle(0.0, 0.3, 0.1)
        nb.addParticle(0.0, 0.3, 0.1)
        sys.addForce(nb)
        plat = mm.Platform.getPlatformByName("OpenCL")
        ctx = mm.Context(sys, mm.VerletIntegrator(0.001), plat, {"Precision": "double"})
        ctx.setPositions([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        ctx.getState(getEnergy=True)
        return True
    except (mm.OpenMMException, RuntimeError):
        return False


def _min_pair_distances(
    pos: np.ndarray,
    box: list[float] | None,
    excluded: set[tuple[int, int]] | None = None,
) -> tuple[float, float]:
    """Return `(min_all_r, min_nonexcluded_r)` across distinct pairs."""
    n = pos.shape[0]
    if n < 2:
        return math.inf, math.inf
    min_all = math.inf
    min_nonexcl = math.inf
    box_arr = np.asarray(box, dtype=np.float64) if box is not None else None
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            if box_arr is not None:
                d = d - box_arr * np.round(d / box_arr)
            r = float(np.linalg.norm(d))
            min_all = min(min_all, r)
            if (excluded is None or (i, j) not in excluded) and r < min_nonexcl:
                min_nonexcl = r
    return min_all, min_nonexcl


def _closest_cutoff_gap(pos: np.ndarray, box: list[float] | None, target: float) -> float:
    n = pos.shape[0]
    if n < 2:
        return math.inf
    best = math.inf
    box_arr = np.asarray(box, dtype=np.float64) if box is not None else None
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            if box_arr is not None:
                d = d - box_arr * np.round(d / box_arr)
            r = float(np.linalg.norm(d))
            best = min(best, abs(r - target))
    return best


def _min_angle_sin(pos: np.ndarray, angles: list[tuple[int, int, int, float, float]]) -> float:
    if not angles:
        return 1.0
    min_s = 1.0
    for i, j, k, _t0, _kt in angles:
        u = pos[i] - pos[j]
        v = pos[k] - pos[j]
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu == 0.0 or nv == 0.0:
            return 0.0
        s = float(np.linalg.norm(np.cross(u / nu, v / nv)))
        min_s = min(min_s, s)
    return min_s


def _min_dihedral_sin_ratio(
    pos: np.ndarray,
    dihedrals: list[tuple[int, int, int, int, int, float, float]],
) -> float:
    if not dihedrals:
        return 1.0
    min_ratio = 1.0
    for i, j, k, l_idx, _n, _ph, _kp in dihedrals:
        b1 = pos[j] - pos[i]
        b2 = pos[k] - pos[j]
        b3 = pos[l_idx] - pos[k]
        b1_sq = float(np.dot(b1, b1))
        b2_sq = float(np.dot(b2, b2))
        b3_sq = float(np.dot(b3, b3))
        if b1_sq == 0.0 or b2_sq == 0.0 or b3_sq == 0.0:
            return 0.0
        m = np.cross(b1, b2)
        nv = np.cross(b2, b3)
        r1 = float(np.dot(m, m)) / (b1_sq * b2_sq)
        r2 = float(np.dot(nv, nv)) / (b2_sq * b3_sq)
        min_ratio = min(min_ratio, r1, r2)
    return min_ratio


def _canonical_exceptions(
    n_atoms: int,
    exclusions: list[tuple[int, int]],
    pairs14: list[tuple[int, int]],
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    excl_set: set[tuple[int, int]] = set()
    for a, b in exclusions:
        if 0 <= a < n_atoms and 0 <= b < n_atoms and a != b:
            excl_set.add((min(a, b), max(a, b)))
    p14_set: set[tuple[int, int]] = set()
    for a, b in pairs14:
        if 0 <= a < n_atoms and 0 <= b < n_atoms and a != b:
            pair = (min(a, b), max(a, b))
            if pair not in excl_set:
                p14_set.add(pair)
    return excl_set, p14_set


def _lean_cell_grid_ok(box: list[float] | None, r_grid: float) -> bool:
    if box is None or r_grid <= 0.0:
        return False
    dims = [math.floor(L / r_grid) for L in box]
    return all(3 <= d <= 64 for d in dims)


def eval_oracle(
    case: FuzzCase,
    *,
    pos_override: list[list[float]] | None = None,
    alpha_override: float | None = None,
    kmax_override: tuple[int, int, int] | None = None,
) -> EngineResult:
    """Evaluate `case` on `atoms-oracle` (binary64 Lean executable)."""
    pos = pos_override if pos_override is not None else case.positions
    try:
        if case.mode == "lj":
            rc = float(case.rc or 2.5)
            method = case.verlet_method
            if method == "verlet" and _lean_cell_grid_ok(
                case.box, rc + case.r_skin + case.delta_round
            ):
                res = oracle.lj_verlet_eval(
                    pos,
                    case.box,
                    case.eps,
                    case.sigma,
                    rc,
                    case.r_skin,
                    shifted=case.shifted,
                    ref_positions=case.ref_positions,
                    delta_round=case.delta_round,
                )
            elif method == "cell_list" and _lean_cell_grid_ok(case.box, rc):
                res = oracle.lj_cell_eval(
                    pos, case.box, case.eps, case.sigma, rc, shifted=case.shifted
                )
            else:
                res = oracle.lj_eval(pos, case.box, case.eps, case.sigma, rc, shifted=case.shifted)
            return EngineResult(
                engine="atoms-oracle",
                energy=float(res["energy"]),
                forces=res["forces"],
                extra={"lrc": float(res["lrc"])},
            )

        if case.mode == "amber":
            res = oracle.amber_eval(
                pos,
                case.charges,
                case.sigmas,
                case.epsilons,
                bonds=case.bonds,
                angles=case.angles,
                dihedrals=case.dihedrals,
                exclusions=case.exclusions,
                pairs14=case.pairs14,
                box=case.box,
                rc=case.rc,
                coulomb_const=case.coulomb_const,
                lj14_scale=case.lj14_scale,
                coulomb14_scale=case.coulomb14_scale,
            )
            return EngineResult(
                engine="atoms-oracle",
                energy=float(res["energy"]),
                forces=res["forces"],
                terms=res["terms"],
            )

        if case.mode == "ewald":
            res = oracle.ewald_eval(
                pos,
                case.charges,
                case.box,
                float(alpha_override if alpha_override is not None else case.alpha),
                float(case.rc or 2.0),
                kmax=kmax_override if kmax_override is not None else case.kmax,
                k_mode=case.k_mode,
                n_sq_max=case.n_sq_max,
                exclusions=case.exclusions,
                pairs14=case.pairs14,
                coulomb14_scale=case.coulomb14_scale,
                coulomb_const=case.coulomb_const,
                exc_pbc=case.exc_pbc,
                include_background=case.include_background,
                include_dipole=case.include_dipole,
                epsilon_surf=case.epsilon_surf,
            )
            return EngineResult(
                engine="atoms-oracle",
                energy=float(res["energy"]),
                forces=res["forces"],
                terms=res["terms"],
            )

        # verlet mode
        rc = float(case.rc or 2.5)
        lj_cfg = {"epsilon": case.eps, "sigma": case.sigma, "rc": rc, "shifted": case.shifted}
        cur_p = [list(r) for r in pos]
        cur_v = [list(r) for r in (case.velocities or [[0.0, 0.0, 0.0]] * len(pos))]
        cur_f = oracle.lj_eval(
            cur_p, case.box, case.eps, case.sigma, rc, shifted=case.shifted
        )["forces"]
        for _ in range(case.n_steps):
            step_res = oracle.verlet_step(
                cur_p, cur_v, cur_f, case.masses, case.dt, box=case.box, lj=lj_cfg
            )
            cur_p = step_res["positions"]
            cur_v = step_res["velocities"]
            cur_f = step_res["forces"]
        if case.wrap_positions and case.box is not None:
            cur_p = wrap_positions(cur_p, case.box, dtype=np.float64, device="cpu").tolist()
        return EngineResult(
            engine="atoms-oracle",
            positions=cur_p,
            velocities=cur_v,
            forces=cur_f,
        )
    except (oracle.OracleError, ValueError, TypeError, RuntimeError) as exc:
        return EngineResult(engine="atoms-oracle", error=f"{type(exc).__name__}: {exc}")


def eval_warp(
    case: FuzzCase,
    *,
    dtype: Any = np.float64,
    device: str = "cuda:0",
    autodiff: bool = False,
    pos_override: np.ndarray | list[list[float]] | None = None,
    alpha_override: float | None = None,
    kmax_override: tuple[int, int, int] | None = None,
) -> EngineResult:
    """Evaluate `case` on NVIDIA Warp (`f64` or `f32`, `cuda:0` or `cpu`)."""
    np_dtype = np.dtype(dtype).type
    tag = f"warp_{'f32' if np_dtype == np.float32 else 'f64'}_{device}"
    if autodiff:
        tag += "_ad"
    pos = np.asarray(pos_override if pos_override is not None else case.positions, dtype=np_dtype)
    try:
        if case.mode == "lj":
            rc = float(case.rc or 2.5)
            if (
                not autodiff
                and case.verlet_method == "verlet"
                and case.ref_positions is not None
                and case.box is not None
            ):
                wp.init()
                resolved_np, scalar_t, vec_t, _ = resolve_dtype(np_dtype)
                pos_np = validate_positions_array(pos, resolved_np)
                ref_np = validate_positions_array(case.ref_positions, resolved_np)
                lrc = lj_lrc(len(pos_np), case.box, case.eps, case.sigma, rc, shifted=case.shifted)
                if len(pos_np) == 0:
                    return EngineResult(
                        engine=tag, energy=0.0, forces=[], extra={"lrc": float(lrc)}
                    )
                ref_wp = wp.array(ref_np, dtype=vec_t, device=device)
                nl = build_verlet_neighbor_list_wp(
                    ref_wp,
                    case.box,
                    rc,
                    case.r_skin,
                    delta_round=case.delta_round,
                    dtype=resolved_np,
                    device=device,
                )
                pos_wp = wp.array(pos_np, dtype=vec_t, device=device)
                forces_wp = wp.empty(len(pos_np), dtype=vec_t, device=device)
                energy_wp = wp.zeros(1, dtype=scalar_t, device=device)
                active_nl = lj_energy_forces_wp(
                    pos_wp,
                    forces_wp,
                    energy_wp,
                    box=case.box,
                    epsilon=case.eps,
                    sigma=case.sigma,
                    rc=rc,
                    shifted=case.shifted,
                    method="verlet",
                    compute_energy=True,
                    r_skin=case.r_skin,
                    delta_round=case.delta_round,
                    neighbor_list=nl,
                    check_displacement=True,
                    criterion=case.displacement_criterion,
                    dtype=resolved_np,
                    device=device,
                )
                if active_nl is None or int(active_nl.overflow_flag.numpy()[0]) != 0:
                    raise RuntimeError("Verlet neighbor list overflowed")
                return EngineResult(
                    engine=tag,
                    energy=float(energy_wp.numpy()[0]),
                    forces=forces_wp.numpy().astype(np.float64).tolist(),
                    extra={"lrc": float(lrc), "verlet_rebuilds": int(active_nl.rebuild_count)},
                )

            fn = lj_forces_autodiff if autodiff else lj_energy_forces
            res = fn(
                pos,
                box=case.box,
                epsilon=case.eps,
                sigma=case.sigma,
                rc=rc,
                shifted=case.shifted,
                method=case.verlet_method,
                r_skin=case.r_skin,
                delta_round=case.delta_round,
                dtype=np_dtype,
                device=device,
            )
            return EngineResult(
                engine=tag,
                energy=float(res.energy),
                forces=res.forces.astype(np.float64).tolist(),
                extra={"lrc": float(res.lrc)},
            )

        if case.mode == "amber":
            sys = AmberSystem(
                charges=case.charges,
                sigmas=case.sigmas,
                epsilons=case.epsilons,
                bonds=case.bonds,
                angles=case.angles,
                dihedrals=case.dihedrals,
                exclusions=case.exclusions,
                pairs14=case.pairs14,
                coulomb_const=case.coulomb_const,
                lj14_scale=case.lj14_scale,
                coulomb14_scale=case.coulomb14_scale,
            )
            if autodiff:
                res = amber_forces_autodiff(
                    pos, sys, box=case.box, rc=case.rc, dtype=np_dtype, device=device
                )
            else:
                res = amber_energy_forces(
                    pos, sys, box=case.box, rc=case.rc, dtype=np_dtype, device=device
                )
            return EngineResult(
                engine=tag,
                energy=float(res.energy),
                forces=res.forces.astype(np.float64).tolist(),
                terms={k: float(v) for k, v in res.terms.items()},
            )

        if case.mode == "ewald":
            assert case.box is not None
            alpha = float(alpha_override if alpha_override is not None else case.alpha)
            kmax = kmax_override if kmax_override is not None else case.kmax
            rc = float(case.rc or 2.0)
            if autodiff:
                energy, forces = ewald_forces_autodiff(
                    pos,
                    case.charges,
                    case.box,
                    alpha,
                    rc,
                    kmax=kmax,
                    exclusions=case.exclusions,
                    pairs14=case.pairs14,
                    coulomb14_scale=case.coulomb14_scale,
                    coulomb_const=case.coulomb_const,
                    k_mode=case.k_mode,
                    n_sq_max=case.n_sq_max,
                    exc_pbc=case.exc_pbc,
                    include_background=case.include_background,
                    include_dipole=case.include_dipole,
                    epsilon_surf=case.epsilon_surf,
                    dtype=np_dtype,
                    device=device,
                )
                return EngineResult(
                    engine=tag,
                    energy=float(energy),
                    forces=forces.astype(np.float64).tolist(),
                )
            res = ewald_energy_forces(
                pos,
                case.charges,
                case.box,
                alpha,
                rc,
                kmax=kmax,
                exclusions=case.exclusions,
                pairs14=case.pairs14,
                coulomb14_scale=case.coulomb14_scale,
                coulomb_const=case.coulomb_const,
                k_mode=case.k_mode,
                n_sq_max=case.n_sq_max,
                exc_pbc=case.exc_pbc,
                include_background=case.include_background,
                include_dipole=case.include_dipole,
                epsilon_surf=case.epsilon_surf,
                dtype=np_dtype,
                device=device,
            )
            return EngineResult(
                engine=tag,
                energy=float(res.energy),
                forces=res.forces.astype(np.float64).tolist(),
                terms={k: float(v) for k, v in res.terms.items()},
            )

        # verlet mode
        rc = float(case.rc or 2.5)
        lj_cfg = {"epsilon": case.eps, "sigma": case.sigma, "rc": rc, "shifted": case.shifted}
        cur_p = pos.copy()
        cur_v = np.asarray(
            case.velocities or [[0.0, 0.0, 0.0]] * len(pos), dtype=np_dtype
        ).copy()
        cur_f = lj_energy_forces(
            cur_p,
            box=case.box,
            epsilon=case.eps,
            sigma=case.sigma,
            rc=rc,
            shifted=case.shifted,
            method=case.verlet_method,
            r_skin=case.r_skin,
            delta_round=case.delta_round,
            dtype=np_dtype,
            device=device,
        ).forces
        for _ in range(case.n_steps):
            step_res = warp_verlet_step(
                cur_p,
                cur_v,
                cur_f,
                case.masses,
                case.dt,
                box=case.box,
                wrap_positions=case.wrap_positions,
                lj=lj_cfg,
                method=case.verlet_method,
                r_skin=case.r_skin,
                delta_round=case.delta_round,
                dtype=np_dtype,
                device=device,
            )
            cur_p = step_res.positions
            cur_v = step_res.velocities
            cur_f = step_res.forces
        return EngineResult(
            engine=tag,
            positions=cur_p.astype(np.float64).tolist(),
            velocities=cur_v.astype(np.float64).tolist(),
            forces=cur_f.astype(np.float64).tolist(),
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        return EngineResult(engine=tag, error=f"{type(exc).__name__}: {exc}")


def eval_openmm(
    case: FuzzCase,
    *,
    platform_name: str = "Reference",
    precision: str = "double",
    pos_override: list[list[float]] | None = None,
) -> EngineResult:
    """Evaluate `case` on OpenMM 8.6.1 (`Reference` or `OpenCL`) with exact convention parity."""
    tag = f"openmm_{platform_name.lower()}"
    if platform_name == "OpenCL":
        tag += f"_{precision}"

    pos = np.asarray(pos_override if pos_override is not None else case.positions, dtype=np.float64)
    n = pos.shape[0]
    if n == 0:
        return EngineResult(engine=tag, error="openmm_precondition: empty system")
    if case.box is not None and case.rc is not None and case.rc >= 0.5 * min(case.box):
        return EngineResult(engine=tag, error="openmm_precondition: rc >= min(box)/2")
    if case.mode == "amber" and any(mult <= 0 for *_, mult, _ph, _kp in case.dihedrals):
        return EngineResult(
            engine=tag, error="openmm_precondition: PeriodicTorsionForce requires periodicity > 0"
        )

    excl_set, p14_set = _canonical_exceptions(n, case.exclusions, case.pairs14)
    min_all_r, min_nonexcl_r = _min_pair_distances(pos, case.box, excl_set)
    if min_nonexcl_r < 1e-12:
        return EngineResult(engine=tag, error="openmm_precondition: coincident non-excluded pair")

    if platform_name == "OpenCL":
        if not opencl_available():
            return EngineResult(engine=tag, error="openmm_precondition: OpenCL unavailable")
        if case.box is not None and np.max(np.abs(pos)) > 1e3 * max(case.box):
            return EngineResult(engine=tag, error="openmm_precondition: |x| > 1e3*L for OpenCL")
        if min_all_r < 0.05:
            return EngineResult(engine=tag, error="openmm_precondition: tiny r < 0.05 for OpenCL")
        if case.rc is not None and _closest_cutoff_gap(pos, case.box, case.rc) <= 1e-4:
            return EngineResult(
                engine=tag, error="openmm_precondition: pair near rc within 1e-4 for OpenCL"
            )

    try:
        omm_sys = mm.System()
        if case.box is not None:
            lx, ly, lz = case.box
            omm_sys.setDefaultPeriodicBoxVectors([lx, 0, 0], [0, ly, 0], [0, 0, lz])
        masses = case.masses if len(case.masses) == n else [1.0] * n
        for m in masses:
            omm_sys.addParticle(float(m))

        if case.mode in ("lj", "verlet"):
            rc = float(case.rc or 2.5)
            if case.shifted:
                sr2 = (case.sigma / rc) ** 2
                sr6 = sr2**3
                u_shift = 4.0 * case.eps * sr6 * (sr6 - 1.0)
                cnb = mm.CustomNonbondedForce(
                    f"4*{case.eps!r}*(({case.sigma!r}/r)^12 - ({case.sigma!r}/r)^6) - ({u_shift!r})"
                )
                cnb.setNonbondedMethod(
                    mm.CustomNonbondedForce.CutoffPeriodic
                    if case.box is not None
                    else mm.CustomNonbondedForce.CutoffNonPeriodic
                )
                cnb.setCutoffDistance(rc)
                cnb.setUseLongRangeCorrection(False)
                for _ in range(n):
                    cnb.addParticle([])
                omm_sys.addForce(cnb)
            else:
                nb = mm.NonbondedForce()
                nb.setNonbondedMethod(
                    mm.NonbondedForce.CutoffPeriodic
                    if case.box is not None
                    else mm.NonbondedForce.CutoffNonPeriodic
                )
                nb.setCutoffDistance(rc)
                nb.setUseDispersionCorrection(False)
                sig_omm = case.sigma if case.sigma > 0.0 else 1.0
                eps_omm = case.eps if case.sigma > 0.0 else 0.0
                for _ in range(n):
                    nb.addParticle(0.0, sig_omm, eps_omm)
                omm_sys.addForce(nb)

        elif case.mode == "amber":
            if case.bonds:
                hb = mm.HarmonicBondForce()
                for i, j, r0, k in case.bonds:
                    hb.addBond(i, j, r0, k)
                omm_sys.addForce(hb)
            if case.angles:
                ha = mm.HarmonicAngleForce()
                for i, j, k, t0, kt in case.angles:
                    ha.addAngle(i, j, k, t0, kt)
                omm_sys.addForce(ha)
            if case.dihedrals:
                pt = mm.PeriodicTorsionForce()
                for i, j, k, l_idx, mult, ph, kp in case.dihedrals:
                    pt.addTorsion(i, j, k, l_idx, mult, ph, kp)
                omm_sys.addForce(pt)

            if case.box is not None and case.rc is not None:
                # Use CustomNonbondedForce + CustomBondForce to match unshifted Coulomb+LJ energy.
                ke = case.coulomb_const
                cnb = mm.CustomNonbondedForce(
                    f"4*eps*((sig/r)^12 - (sig/r)^6) + {ke!r}*q1*q2/r; "
                    "eps=sqrt(eps1*eps2); sig=0.5*(sig1+sig2)"
                )
                cnb.addPerParticleParameter("q")
                cnb.addPerParticleParameter("sig")
                cnb.addPerParticleParameter("eps")
                cnb.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
                cnb.setCutoffDistance(float(case.rc))
                cnb.setUseLongRangeCorrection(False)
                for idx in range(n):
                    cnb.addParticle([case.charges[idx], case.sigmas[idx], case.epsilons[idx]])
                for i, j in sorted(excl_set | p14_set):
                    cnb.addExclusion(i, j)
                omm_sys.addForce(cnb)
                if p14_set:
                    cb = mm.CustomBondForce(
                        f"4*eps14*((sig14/r)^12 - (sig14/r)^6) + {ke!r}*qq14/r"
                    )
                    cb.addPerBondParameter("eps14")
                    cb.addPerBondParameter("sig14")
                    cb.addPerBondParameter("qq14")
                    cb.setUsesPeriodicBoundaryConditions(True)
                    for i, j in sorted(p14_set):
                        eps14 = case.lj14_scale * math.sqrt(case.epsilons[i] * case.epsilons[j])
                        sig14 = 0.5 * (case.sigmas[i] + case.sigmas[j])
                        qq14 = case.coulomb14_scale * case.charges[i] * case.charges[j]
                        cb.addBond(i, j, [eps14, sig14, qq14])
                    omm_sys.addForce(cb)
            else:
                nb = mm.NonbondedForce()
                nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
                for idx in range(n):
                    sig_omm = case.sigmas[idx] if case.sigmas[idx] > 0.0 else 1.0
                    eps_omm = case.epsilons[idx] if case.sigmas[idx] > 0.0 else 0.0
                    nb.addParticle(case.charges[idx], sig_omm, eps_omm)
                for i, j in sorted(excl_set):
                    nb.addException(i, j, 0.0, 1.0, 0.0)
                for i, j in sorted(p14_set):
                    eps14 = case.lj14_scale * math.sqrt(case.epsilons[i] * case.epsilons[j])
                    sig14 = 0.5 * (case.sigmas[i] + case.sigmas[j])
                    qq14 = case.coulomb14_scale * case.charges[i] * case.charges[j]
                    nb.addException(i, j, qq14, sig14 if sig14 > 0.0 else 1.0, eps14)
                omm_sys.addForce(nb)

        elif case.mode == "ewald":
            if case.box is None or case.rc is None:
                return EngineResult(engine=tag, error="openmm_precondition: ewald requires box/rc")
            if case.k_mode != "box" or case.include_dipole or not case.include_background:
                return EngineResult(
                    engine=tag,
                    error="openmm_precondition: Ewald matches k_mode=box, tinfoil+bg only",
                )
            nb = mm.NonbondedForce()
            nb.setNonbondedMethod(mm.NonbondedForce.Ewald)
            nb.setCutoffDistance(float(case.rc))
            nb.setEwaldErrorTolerance(float(case.ewald_tol))
            nb.setUseDispersionCorrection(False)
            nb.setExceptionsUsePeriodicBoundaryConditions(bool(case.exc_pbc))
            for q in case.charges:
                nb.addParticle(float(q), 1.0, 0.0)
            for i, j in sorted(excl_set):
                nb.addException(i, j, 0.0, 1.0, 0.0)
            for i, j in sorted(p14_set):
                qq14 = case.coulomb14_scale * case.charges[i] * case.charges[j]
                nb.addException(i, j, qq14, 1.0, 0.0)
            omm_sys.addForce(nb)

        plat = mm.Platform.getPlatformByName(platform_name)
        props = {"Precision": precision} if platform_name == "OpenCL" else {}

        if case.mode == "verlet":
            integrator: mm.Integrator = mm.CustomIntegrator(case.dt)
            integrator.addUpdateContextState()
            integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
            integrator.addComputePerDof("x", "x + dt*v")
            integrator.addComputePerDof("v", "v + 0.5*dt*f/m")
            ctx = mm.Context(omm_sys, integrator, plat, props)
            ctx.setPositions(pos)
            vel = np.asarray(
                case.velocities or [[0.0, 0.0, 0.0]] * n, dtype=np.float64
            )
            ctx.setVelocities(vel)
            integrator.step(case.n_steps)
            st = ctx.getState(getPositions=True, getVelocities=True, getForces=True)
            p_out = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            v_out = st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            f_out = st.getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole / unit.nanometer
            )
            if case.wrap_positions and case.box is not None:
                p_out = wrap_positions(p_out, case.box, dtype=np.float64, device="cpu")
            return EngineResult(
                engine=tag,
                positions=np.asarray(p_out, dtype=np.float64).tolist(),
                velocities=np.asarray(v_out, dtype=np.float64).tolist(),
                forces=np.asarray(f_out, dtype=np.float64).tolist(),
            )

        integrator = mm.VerletIntegrator(0.001)
        ctx = mm.Context(omm_sys, integrator, plat, props)
        ctx.setPositions(pos)
        st = ctx.getState(getEnergy=True, getForces=True)
        e_val = float(st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        f_val = np.asarray(
            st.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer),
            dtype=np.float64,
        )
        return EngineResult(engine=tag, energy=e_val, forces=f_val.tolist())
    except (mm.OpenMMException, ValueError, TypeError, RuntimeError) as exc:
        return EngineResult(engine=tag, error=f"{type(exc).__name__}: {exc}")


def _compare_ef(
    res_a: EngineResult,
    res_b: EngineResult,
    *,
    e_atol: float,
    e_rtol: float,
    f_atol: float,
    f_rtol: float,
    e_scale_extra: float = 0.0,
) -> tuple[bool, float, float, str]:
    if res_a.error is not None or res_b.error is not None:
        return False, 0.0, 0.0, f"error: a={res_a.error}, b={res_b.error}"
    assert res_a.energy is not None and res_b.energy is not None
    assert res_a.forces is not None and res_b.forces is not None
    if not math.isfinite(res_a.energy) or not math.isfinite(res_b.energy):
        return False, math.inf, math.inf, "non-finite energy"
    fa = np.asarray(res_a.forces, dtype=np.float64)
    fb = np.asarray(res_b.forces, dtype=np.float64)
    if not (np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))):
        return False, abs(res_a.energy - res_b.energy), math.inf, "non-finite forces"
    de = abs(res_a.energy - res_b.energy)
    df = float(np.max(np.abs(fa - fb))) if fa.size else 0.0
    e_ref = max(1.0, abs(res_a.energy), abs(res_b.energy), e_scale_extra)
    f_ref = max(1.0, float(np.max(np.abs(fa))) if fa.size else 0.0, float(np.max(np.abs(fb))) if fb.size else 0.0)
    ok_e = de <= e_atol + e_rtol * e_ref
    ok_f = df <= f_atol + f_rtol * f_ref
    return (ok_e and ok_f), de, df, f"dE={de:.3e}, max|dF|={df:.3e}"


def _finite_energy(res: EngineResult) -> float:
    if res.energy is None or not math.isfinite(res.energy):
        return 0.0
    return abs(float(res.energy))


def _finite_max_forces(res: EngineResult) -> float:
    if not res.forces:
        return 0.0
    arr = np.asarray(res.forces, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.max(np.abs(fin))) if fin.size else 0.0


def _ref_scales(ref_res: EngineResult, e_scale_extra: float = 0.0) -> tuple[float, float]:
    e_ref = max(1.0, _finite_energy(ref_res), e_scale_extra)
    f_ref = max(1.0, _finite_max_forces(ref_res))
    return e_ref, f_ref


def _angle_force_bound(
    pos: np.ndarray,
    angles: list[tuple[int, int, int, float, float]],
) -> float:
    total = 0.0
    for i, j, k, _t0, kt in angles:
        rij = float(np.linalg.norm(pos[i] - pos[j]))
        rkj = float(np.linalg.norm(pos[k] - pos[j]))
        rmin = max(1e-6, min(rij, rkj))
        total += abs(kt) * math.pi / rmin
    return total


def _dihedral_energy_bound(
    dihedrals: list[tuple[int, int, int, int, int, float, float]],
) -> float:
    return sum(2.0 * abs(kp) for *_head, kp in dihedrals)


def _dihedral_force_numerator(
    pos: np.ndarray,
    dihedrals: list[tuple[int, int, int, int, int, float, float]],
) -> float:
    total = 0.0
    for i, j, k, l_idx, mult, _ph, kp in dihedrals:
        b1 = float(np.linalg.norm(pos[j] - pos[i]))
        b2 = float(np.linalg.norm(pos[k] - pos[j]))
        b3 = float(np.linalg.norm(pos[l_idx] - pos[k]))
        rmin = max(1e-6, min(b1, b2, b3))
        total += max(1, abs(mult)) * abs(kp) / rmin
    return total


def _cutoff_jump_bounds(
    case: FuzzCase,
    pos: np.ndarray,
    tol_gap: float,
    *,
    alpha_override: float | None = None,
) -> tuple[float, float]:
    """Analytical energy & force jump bound over pairs within `tol_gap` of `case.rc`."""
    if case.rc is None or pos.shape[0] < 2:
        return 0.0, 0.0
    rc = float(case.rc)
    n = pos.shape[0]
    box_arr = np.asarray(case.box, dtype=np.float64) if case.box is not None else None
    excl_set, p14_set = _canonical_exceptions(n, case.exclusions, case.pairs14)

    jump_e = 0.0
    jump_f = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            if box_arr is not None:
                d = d - box_arr * np.round(d / box_arr)
            r = float(np.linalg.norm(d))
            if abs(r - rc) > tol_gap or r <= 0.0:
                continue
            r_eff = max(r, 1e-12)
            if case.mode in ("lj", "verlet"):
                sr = case.sigma / r_eff
                sr6 = sr**6
                u = 4.0 * case.eps * (sr6 * sr6 - sr6)
                if case.shifted:
                    sr_c = case.sigma / rc
                    sr6_c = sr_c**6
                    u -= 4.0 * case.eps * (sr6_c * sr6_c - sr6_c)
                f = (24.0 * case.eps / r_eff) * abs(2.0 * sr6 * sr6 - sr6)
                jump_e += abs(u)
                jump_f += f
            elif case.mode == "amber":
                if (i, j) in excl_set:
                    continue
                lj_sc = case.lj14_scale if (i, j) in p14_set else 1.0
                qq_sc = case.coulomb14_scale if (i, j) in p14_set else 1.0
                sig_ij = 0.5 * (case.sigmas[i] + case.sigmas[j])
                eps_ij = math.sqrt(case.epsilons[i] * case.epsilons[j])
                sr = sig_ij / r_eff
                sr6 = sr**6
                u_lj = lj_sc * 4.0 * eps_ij * abs(sr6 * sr6 - sr6)
                f_lj = lj_sc * (24.0 * eps_ij / r_eff) * abs(2.0 * sr6 * sr6 - sr6)
                qq = qq_sc * case.coulomb_const * abs(case.charges[i] * case.charges[j])
                jump_e += u_lj + qq / r_eff
                jump_f += f_lj + qq / (r_eff * r_eff)
            elif case.mode == "ewald":
                if (i, j) in excl_set:
                    continue
                qq_sc = case.coulomb14_scale if (i, j) in p14_set else 1.0
                qq = qq_sc * case.coulomb_const * abs(case.charges[i] * case.charges[j])
                alpha_val = float(alpha_override if alpha_override is not None else case.alpha)
                ar = alpha_val * r_eff
                erfc_ar = math.erfc(ar)
                exp_ar2 = math.exp(-(ar * ar))
                jump_e += qq * erfc_ar / r_eff
                jump_f += qq * (
                    erfc_ar / (r_eff * r_eff)
                    + (2.0 * alpha_val / math.sqrt(math.pi)) * exp_ar2 / r_eff
                )
    return jump_e, jump_f


_WAIVABLE_PARITY_TAGS: frozenset[str] = frozenset(
    {
        "lj_parity",
        "amber_parity",
        "ewald_parity",
        "verlet_parity",
        "autodiff_parity",
        "lj_f32_parity",
        "amber_f32_parity",
        "ewald_f32_parity",
        "lj_openmm_parity",
        "amber_openmm_parity",
        "ewald_openmm_parity",
        "verlet_openmm_parity",
        "lj_opencl_parity",
        "amber_opencl_parity",
        "ewald_opencl_parity",
        "lj_global_invariance",
        "lj_lattice_invariance",
        "amber_global_invariance",
        "ewald_global_invariance",
        "ewald_lattice_invariance",
    }
)


def _make_discrepancy(
    case: FuzzCase,
    pair: str,
    tag: str,
    classification: DiscrepancyClass,
    reason: str,
    *,
    de: float = 0.0,
    df: float = 0.0,
    dp: float = 0.0,
    dv: float = 0.0,
) -> Discrepancy:
    return Discrepancy(
        family=case.family,
        seed=case.seed,
        pair=pair,
        tag=tag,
        classification=classification,
        reason=reason,
        max_energy_diff=float(de) if math.isfinite(de) else math.inf,
        max_force_diff=float(df) if math.isfinite(df) else math.inf,
        max_pos_diff=float(dp) if math.isfinite(dp) else math.inf,
        max_vel_diff=float(dv) if math.isfinite(dv) else math.inf,
        original_n_atoms=case.n_atoms,
    )


def _triage_discrepancy(
    case: FuzzCase,
    pair: str,
    tag: str,
    detail: str,
    *,
    de: float = 0.0,
    df: float = 0.0,
    dp: float = 0.0,
    dv: float = 0.0,
    e_ref: float = 1.0,
    f_ref: float = 1.0,
) -> Discrepancy:
    is_error = ("error:" in detail) or ("_error" in tag)
    is_nonfinite = ("non-finite" in detail) or not (
        math.isfinite(de) and math.isfinite(df) and math.isfinite(dp) and math.isfinite(dv)
    )

    # Gate 1: Reject all engine/wrapper errors and all non-waivable tags fail-closed.
    if is_error or tag not in _WAIVABLE_PARITY_TAGS:
        return _make_discrepancy(
            case, pair, tag, "genuine_bug", detail, de=de, df=df, dp=dp, dv=dv
        )

    pos = np.asarray(case.positions, dtype=np.float64)
    box = case.box
    rc = case.rc
    min_s = _min_angle_sin(pos, case.angles)
    min_dih = _min_dihedral_sin_ratio(pos, case.dihedrals)
    rc_gap = _closest_cutoff_gap(pos, box, rc) if rc is not None else math.inf
    max_coord = float(np.max(np.abs(pos))) if pos.size else 0.0
    max_box = max(box) if box is not None else 1.0
    ulp_coord = math.ulp(max_coord) if max_coord > 0.0 else 0.0
    angle_f_bound = _angle_force_bound(pos, case.angles)
    dih_e_bound = _dihedral_energy_bound(case.dihedrals)
    dih_f_num = _dihedral_force_numerator(pos, case.dihedrals)
    q_abs_sum = sum(abs(q) for q in case.charges)

    # Gate 2: Non-finite outputs are genuine bugs everywhere except OpenMM Reference's
    # unguarded mSq * nSq <= 1e-280 dihedral underflow in amber mode.
    if is_nonfinite:
        if (
            pair == "oracle vs openmm_reference"
            and tag == "amber_openmm_parity"
            and case.mode == "amber"
            and bool(case.dihedrals)
            and (min_dih == 0.0 or min_dih <= 1e-280)
            and (
                (math.isfinite(de) and de <= 2.5 * dih_e_bound + 1e-4 * max(1.0, e_ref))
                or (0.0 < min_dih <= 1e-280 and "non-finite energy" in detail)
            )
        ):
            return _make_discrepancy(
                case,
                pair,
                tag,
                "documented_regime",
                (
                    f"OpenMM Reference lacks 1e-280 dihedral guard "
                    f"(min_dih={min_dih:.2e}); {detail}"
                ),
                de=de,
                df=df,
                dp=dp,
                dv=dv,
            )
        return _make_discrepancy(
            case, pair, tag, "genuine_bug", detail, de=de, df=df, dp=dp, dv=dv
        )

    # Gate 3: Fail-closed exact (pair, case.mode, tag) dispatch.
    classification: DiscrepancyClass = "genuine_bug"
    reason = detail

    if pair == "oracle vs openmm_reference":
        if case.mode == "verlet" and tag == "verlet_openmm_parity":
            if (
                box is not None
                and max_coord > 1e4 * max_box
                and dp <= 10.0 * ulp_coord
                and dv <= 1e-10
            ):
                classification = "documented_regime"
                reason = (
                    f"f64 ULP quantization at |x|={max_coord:.2e} "
                    f"(ulp={ulp_coord:.2e}); {detail}"
                )
        elif case.mode in ("lj", "amber", "ewald") and tag == f"{case.mode}_openmm_parity":
            if (
                case.mode == "amber"
                and (min_dih == 0.0 or min_dih <= 1e-280)
                and de <= 2.5 * dih_e_bound + 1e-4 * max(1.0, e_ref)
                and df
                <= max(
                    2.0 * angle_f_bound,
                    10.0 * max(1.0, dih_f_num) / max(math.sqrt(max(min_dih, 0.0)), 1e-160),
                    2.0 * max(1.0, f_ref),
                )
            ):
                classification = "documented_regime"
                reason = (
                    f"OpenMM Reference lacks 1e-280 dihedral guard "
                    f"(min_dih={min_dih:.2e}); {detail}"
                )
            elif (
                case.mode == "amber"
                and min_s <= 1e-5
                and de
                <= 1e-3 * max(1.0, e_ref) + (2.5 * dih_e_bound if min_dih <= 1e-12 else 0.0)
                and df
                <= 2.0 * (max(1.0, f_ref) + angle_f_bound)
                + (
                    (1e-9 / math.sqrt(min_dih)) * max(1.0, f_ref)
                    if 0.0 < min_dih <= 1e-6
                    else 0.0
                )
            ):
                classification = "documented_regime"
                reason = (
                    f"OpenMM Reference clamps |v1 x v0| at 1e-6 + acos near pi "
                    f"(sin(theta)={min_s:.2e}); {detail}"
                )
            elif (
                case.mode == "amber"
                and 0.0 < min_dih <= 1e-6
                and de <= 1e-9 * max(1.0, e_ref)
                and df <= (1e-10 / math.sqrt(min_dih)) * max(1.0, f_ref)
            ):
                classification = "documented_regime"
                reason = (
                    f"Near-collinear dihedral conditioning "
                    f"(sin={math.sqrt(min_dih):.2e}); {detail}"
                )
            elif rc is not None and rc_gap <= 1e-11:
                alpha_omm = None
                if case.mode == "ewald" and box is not None:
                    alpha_omm, _ = ewald_choose_parameters(
                        box, rc, tol=case.ewald_tol, certified=False
                    )
                jump_e, jump_f = _cutoff_jump_bounds(case, pos, 1e-10, alpha_override=alpha_omm)
                if (
                    de <= 1.2 * jump_e + 1e-7 * max(1.0, e_ref)
                    and df <= 1.2 * jump_f + 1e-7 * max(1.0, f_ref)
                ):
                    classification = "documented_regime"
                    reason = (
                        f"{case.mode} r<rc vs OpenMM Reference r<=rc boundary "
                        f"({rc_gap:.2e}); {detail}"
                    )
            elif (
                box is not None
                and max_coord > 1e4 * max_box
                and de <= 1e-7
                and df <= 100.0 * ulp_coord * max(1.0, f_ref)
            ):
                classification = "documented_regime"
                reason = (
                    f"f64 ULP quantization at |x|={max_coord:.2e} "
                    f"(ulp={ulp_coord:.2e}); {detail}"
                )
    elif (
        pair == "oracle vs openmm_opencl"
        and case.mode in ("lj", "amber", "ewald")
        and tag == f"{case.mode}_opencl_parity"
    ):
        if (
            q_abs_sum > 50.0
            and f_ref > 2.0e9
            and de <= max(1.0, 1e-5 * max(1.0, e_ref))
            and df <= min(2.1 * f_ref, f_ref + 2.2e9)
        ):
            classification = "documented_regime"
            reason = (
                f"OpenMM OpenCL fixed-point force saturation at 2^31 "
                f"(f_ref={f_ref:.2e}); {detail}"
            )
        elif (
            case.mode == "amber"
            and min_s <= 1e-5
            and de <= 1e-3 * max(1.0, e_ref) + (2.5 * dih_e_bound if min_dih <= 1e-12 else 0.0)
            and df
            <= 2.0 * (max(1.0, f_ref) + angle_f_bound)
            + (2.2e9 if min_dih <= 1e-12 else 0.0)
        ):
            classification = "documented_regime"
            reason = (
                f"OpenMM OpenCL collinear angle clamp / f32 precision "
                f"(sin(theta)={min_s:.2e}); {detail}"
            )
        elif (
            case.mode == "amber"
            and min_dih <= 1e-12
            and de <= 2.5 * dih_e_bound + 1e-3 * max(1.0, e_ref)
            and df <= 2.0 * max(1.0, f_ref) + 2.2e9
        ):
            classification = "documented_regime"
            reason = (
                f"OpenMM OpenCL degenerate dihedral / 2^31 saturation "
                f"(min_dih={min_dih:.2e}); {detail}"
            )
    elif (
        pair == "warp_f64 vs warp_f64_ad"
        and tag == "autodiff_parity"
        and case.mode == "amber"
    ):
        if (
            0.0 < min_dih <= 1e-12
            and de <= 1e-10 * max(1.0, e_ref)
            and df <= min(0.5 * max(1.0, f_ref), (1e-12 / math.sqrt(min_dih)) * max(1.0, f_ref))
        ):
            classification = "documented_regime"
            reason = (
                f"wp.Tape dihedral AD conditioning at sin={math.sqrt(min_dih):.2e}; {detail}"
            )
    elif (
        pair == "oracle_pos32 vs warp_f32"
        and case.mode in ("lj", "amber", "ewald")
        and tag == f"{case.mode}_f32_parity"
    ):
        ulp32 = float(np.spacing(np.float32(max_coord))) if max_coord > 0.0 else 0.0
        if box is not None and max_coord > 1e3 * max_box:
            if case.mode == "ewald":
                if (
                    de <= 0.05 * max(1.0, e_ref) + 5.0 * ulp32
                    and df
                    <= max(2.0, 2.0 * max(1.0, f_ref) * min(1.0, 5.0 * ulp32) + 5.0 * ulp32)
                ):
                    classification = "documented_regime"
                    reason = (
                        f"f32 huge-coordinate Ewald phase quantization "
                        f"(|x|={max_coord:.2e}, ulp32={ulp32:.2e}); {detail}"
                    )
            elif (
                de <= max(2.0, 5.0 * ulp32 * max(1.0, e_ref))
                and df <= max(5.0, 10.0 * ulp32 * max(1.0, f_ref))
            ):
                classification = "documented_regime"
                reason = (
                    f"f32 huge-coordinate mantissa quantization "
                    f"(|x|={max_coord:.2e}, ulp32={ulp32:.2e}); {detail}"
                )
        elif case.mode == "ewald" and box is not None and max_coord > 10.0 * max_box:
            if (
                de <= 0.05 * max(1.0, e_ref) + 5.0 * ulp32
                and df <= max(1.0, 2.0 * max(1.0, f_ref) * min(1.0, 5.0 * ulp32) + 5.0 * ulp32)
            ):
                classification = "documented_regime"
                reason = (
                    f"f32 Ewald unwrapped cos(k.r) phase quantization "
                    f"(|x|={max_coord:.2e}); {detail}"
                )
        elif rc is not None and rc_gap <= 1e-4:
            jump_e, jump_f = _cutoff_jump_bounds(case, pos, 2e-4)
            if (
                de <= 1.5 * jump_e + 5e-4 * max(1.0, e_ref) + 1e-2
                and df <= 1.5 * jump_f + 1e-3 * max(1.0, f_ref) + 1e-1
            ):
                classification = "documented_regime"
                reason = f"f32 discontinuous cutoff boundary flip (gap={rc_gap:.2e}); {detail}"
        elif (
            case.mode == "amber"
            and min_s <= 1e-4
            and de <= 1e-3 * max(1.0, e_ref) + (2.5 * dih_e_bound if min_dih <= 1e-12 else 0.0)
            and df
            <= 2.0
            * (
                max(1.0, f_ref)
                + angle_f_bound
                + (
                    dih_f_num / max(1e-15, math.sqrt(max(min_dih, 0.0)) - 1e-5)
                    if min_dih <= 1e-8
                    else 0.0
                )
            )
        ):
            classification = "documented_regime"
            reason = f"f32 off-axis collinear angle rounding (sin={min_s:.2e}); {detail}"
        elif (
            case.mode == "amber"
            and min_dih <= 1e-16
            and de <= 2.5 * dih_e_bound + 1e-3 * max(1.0, e_ref)
            and df
            <= 2.0
            * (
                max(1.0, f_ref)
                + angle_f_bound
                + dih_f_num / max(1e-15, math.sqrt(max(min_dih, 0.0)) - 1e-5)
            )
        ):
            classification = "documented_regime"
            reason = f"f32 dihedral relative collinearity guard (ratio={min_dih:.2e}); {detail}"
        elif case.mode in ("ewald", "amber") and q_abs_sum > 50.0:
            u_f32 = 2.0**-24
            q_scale = case.coulomb_const * (q_abs_sum**2)
            if (
                de <= 1e-5 * max(1.0, e_ref) + q_scale * u_f32
                and df <= max(1.0, 5e-3 * max(1.0, f_ref), 5e-2 * q_scale * u_f32)
            ):
                classification = "documented_regime"
                reason = (
                    f"f32 large cancelling-charge conditioning "
                    f"(q_abs_sum={q_abs_sum:.1f}); {detail}"
                )
    elif pair == "oracle vs warp_f64":
        if case.mode == "verlet" and tag == "verlet_parity":
            if (
                box is not None
                and max_coord > 1e4 * max_box
                and dp <= 10.0 * ulp_coord
                and dv <= 1e-10
            ):
                classification = "documented_regime"
                reason = (
                    f"f64 ULP quantization at |x|={max_coord:.2e} "
                    f"(ulp={ulp_coord:.2e}); {detail}"
                )
        elif case.mode in ("lj", "amber", "ewald") and tag == f"{case.mode}_parity":
            if case.mode == "lj" and rc is not None and rc_gap <= 1e-12:
                jump_e, jump_f = _cutoff_jump_bounds(case, pos, 1e-11)
                if (
                    de <= 1.2 * jump_e + 1e-9 * max(1.0, e_ref)
                    and df <= 1.2 * jump_f + 1e-8 * max(1.0, f_ref)
                ):
                    classification = "documented_regime"
                    reason = (
                        f"f64 1-ULP PBC wrap difference on exact cutoff boundary "
                        f"(gap={rc_gap:.2e}); {detail}"
                    )
            elif (
                case.mode == "amber"
                and 0.0 < min_dih <= 1e-12
                and de <= 1e-9 * max(1.0, e_ref)
                and df
                <= min(0.1 * max(1.0, f_ref), (1e-14 / math.sqrt(min_dih)) * max(1.0, f_ref))
            ):
                classification = "documented_regime"
                reason = (
                    f"f64 near-collinear dihedral conditioning "
                    f"(sin={math.sqrt(min_dih):.2e}); {detail}"
                )
            elif (
                box is not None
                and max_coord > 1e4 * max_box
                and de <= 1e-7
                and df <= 100.0 * ulp_coord * max(1.0, f_ref)
            ):
                classification = "documented_regime"
                reason = (
                    f"f64 ULP quantization at |x|={max_coord:.2e} "
                    f"(ulp={ulp_coord:.2e}); {detail}"
                )
    elif (
        pair == "warp_f64_invariance"
        and case.mode in ("lj", "amber", "ewald")
        and tag in (f"{case.mode}_global_invariance", f"{case.mode}_lattice_invariance")
    ):
        if case.mode == "ewald" and box is not None and max_coord > 1e3 * max_box:
            k_scale = 2.0 * math.pi * max(case.kmax) / max(1e-12, min(box))
            if (
                de <= 100.0 * max(1.0, k_scale) * ulp_coord * max(1.0, e_ref) + 1e-7
                and df <= 500.0 * max(1.0, k_scale) * ulp_coord * max(1.0, f_ref) + 1e-6
            ):
                classification = "documented_regime"
                reason = (
                    f"Ewald unwrapped dot(k, r) phase precision at "
                    f"|x|={max_coord:.2e}; {detail}"
                )
        elif (
            box is not None
            and max_coord > 1e4 * max_box
            and de <= 1e-7
            and df <= 100.0 * ulp_coord * max(1.0, f_ref)
        ):
            classification = "documented_regime"
            reason = (
                f"f64 ULP quantization at |x|={max_coord:.2e} "
                f"(ulp={ulp_coord:.2e}); {detail}"
            )

    return _make_discrepancy(
        case, pair, tag, classification, reason, de=de, df=df, dp=dp, dv=dv
    )


def evaluate_case_discrepancies(
    case: FuzzCase,
    *,
    opencl: bool = False,
    check_cpu_warp: bool = False,
    check_autodiff: bool = True,
) -> list[Discrepancy]:
    """Run all applicable cross-engine & invariant checks on `case` and return discrepancies."""
    discrepancies: list[Discrepancy] = []
    pos64 = np.asarray(case.positions, dtype=np.float64)
    pos32 = pos64.astype(np.float32)

    # 1. `atoms-oracle` vs `Warp f64` (`cuda:0`)
    ora = eval_oracle(case)
    wf64 = eval_warp(case, dtype=np.float64, device="cuda:0", autodiff=False)

    if case.mode == "verlet":
        if ora.error is not None or wf64.error is not None:
            discrepancies.append(
                _triage_discrepancy(
                    case,
                    "oracle vs warp_f64",
                    "verlet_error",
                    f"error: ora={ora.error}, warp={wf64.error}",
                )
            )
        else:
            op = np.asarray(ora.positions, dtype=np.float64)
            ov = np.asarray(ora.velocities, dtype=np.float64)
            wp_out = np.asarray(wf64.positions, dtype=np.float64)
            wv_out = np.asarray(wf64.velocities, dtype=np.float64)
            of_ok = ora.forces is None or np.all(
                np.isfinite(np.asarray(ora.forces, dtype=np.float64))
            )
            wf_ok = wf64.forces is None or np.all(
                np.isfinite(np.asarray(wf64.forces, dtype=np.float64))
            )
            v0 = np.asarray(
                case.velocities or [[0.0, 0.0, 0.0]] * case.n_atoms, dtype=np.float64
            )
            if not (
                np.all(np.isfinite(op))
                and np.all(np.isfinite(ov))
                and np.all(np.isfinite(wp_out))
                and np.all(np.isfinite(wv_out))
                and of_ok
                and wf_ok
            ):
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "oracle vs warp_f64",
                        "verlet_parity",
                        "non-finite verlet positions/velocities/forces",
                        dp=math.inf,
                        dv=math.inf,
                    )
                )
            else:
                dp = float(np.max(np.abs(op - wp_out)))
                dv = float(np.max(np.abs(ov - wv_out)))
                if dp > 1e-10 or dv > 1e-10:
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs warp_f64",
                            "verlet_parity",
                            f"max|dpos|={dp:.3e}, max|dvel|={dv:.3e}",
                            dp=dp,
                            dv=dv,
                        )
                    )
                # Check momentum conservation and wrap bounds
                masses = np.asarray(case.masses, dtype=np.float64)[:, None]
                p_init = np.sum(masses * v0, axis=0)
                p_final = np.sum(masses * wv_out, axis=0)
                mom_drift = float(np.max(np.abs(p_final - p_init)))
                if not math.isfinite(mom_drift) or mom_drift > 1e-9 * max(
                    1.0, float(np.sum(np.abs(masses * v0)))
                ):
                    mom_detail = (
                        "non-finite momentum drift"
                        if not math.isfinite(mom_drift)
                        else f"momentum drift={mom_drift:.3e}"
                    )
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "warp_f64_momentum",
                            "momentum_drift",
                            mom_detail,
                            dv=mom_drift if math.isfinite(mom_drift) else math.inf,
                        )
                    )
                if case.wrap_positions and case.box is not None:
                    if not np.all(np.isfinite(wp_out)):
                        discrepancies.append(
                            _triage_discrepancy(
                                case,
                                "warp_f64_wrap",
                                "wrap_bounds",
                                "non-finite wrapped coordinates",
                                dp=math.inf,
                            )
                        )
                    else:
                        for d, L in enumerate(case.box):
                            if np.any(wp_out[:, d] < 0.0) or np.any(wp_out[:, d] >= L):
                                discrepancies.append(
                                    _triage_discrepancy(
                                        case,
                                        "warp_f64_wrap",
                                        "wrap_bounds",
                                        f"wrapped coordinate outside [0, {L})",
                                    )
                                )
                                break

                # Time-reversibility check (forward N steps, negate v, forward N steps, negate v)
                if not case.wrap_positions:
                    rev_case = case.clone()
                    rev_case.positions = wp_out.tolist()
                    rev_case.velocities = (-wv_out).tolist()
                    rev_case.wrap_positions = False
                    rev_res = eval_warp(rev_case, dtype=np.float64, device="cuda:0")
                    if rev_res.error is not None:
                        discrepancies.append(
                            _triage_discrepancy(
                                case,
                                "warp_f64_reversibility",
                                "time_reversibility",
                                f"error: {rev_res.error}",
                            )
                        )
                    elif rev_res.positions is not None:
                        rp = np.asarray(rev_res.positions, dtype=np.float64)
                        rv = -np.asarray(rev_res.velocities, dtype=np.float64)
                        if not (np.all(np.isfinite(rp)) and np.all(np.isfinite(rv))):
                            discrepancies.append(
                                _triage_discrepancy(
                                    case,
                                    "warp_f64_reversibility",
                                    "time_reversibility",
                                    "non-finite reversible trajectory",
                                    dp=math.inf,
                                    dv=math.inf,
                                )
                            )
                        else:
                            rev_dp = float(np.max(np.abs(rp - pos64)))
                            rev_dv = float(np.max(np.abs(rv - v0)))
                            if rev_dp > 1e-8 or rev_dv > 1e-7:
                                discrepancies.append(
                                    _triage_discrepancy(
                                        case,
                                        "warp_f64_reversibility",
                                        "time_reversibility",
                                        f"rev_dp={rev_dp:.3e}, rev_dv={rev_dv:.3e}",
                                        dp=rev_dp,
                                        dv=rev_dv,
                                    )
                                )
    else:
        e_scale = 0.0
        if ora.terms is not None:
            e_scale = sum(abs(v) for v in ora.terms.values())
        e_ref_ora, f_ref_ora = _ref_scales(ora, e_scale_extra=e_scale)
        ok, de, df, detail = _compare_ef(
            ora, wf64, e_atol=1e-9, e_rtol=1e-10, f_atol=1e-8, f_rtol=1e-10, e_scale_extra=e_scale
        )
        if not ok:
            discrepancies.append(
                _triage_discrepancy(
                    case,
                    "oracle vs warp_f64",
                    f"{case.mode}_parity",
                    detail,
                    de=de,
                    df=df,
                    e_ref=e_ref_ora,
                    f_ref=f_ref_ora,
                )
            )
        if ora.terms is not None and wf64.terms is not None:
            for tname in sorted(set(ora.terms) | set(wf64.terms)):
                if tname not in ora.terms or tname not in wf64.terms:
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs warp_f64",
                            f"term_{tname}_mismatch",
                            (
                                f"missing term {tname}: "
                                f"ora={'present' if tname in ora.terms else 'missing'}, "
                                f"warp={'present' if tname in wf64.terms else 'missing'}"
                            ),
                            de=math.inf,
                            e_ref=e_ref_ora,
                            f_ref=f_ref_ora,
                        )
                    )
                    break
                ov = ora.terms[tname]
                wv = wf64.terms[tname]
                if not (math.isfinite(ov) and math.isfinite(wv)):
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs warp_f64",
                            f"term_{tname}_mismatch",
                            f"non-finite term {tname}: ora={ov}, warp={wv}",
                            de=math.inf,
                            e_ref=e_ref_ora,
                            f_ref=f_ref_ora,
                        )
                    )
                    break
                if abs(ov - wv) > 1e-9 + 1e-10 * max(1.0, abs(ov), abs(wv), e_scale):
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs warp_f64",
                            f"term_{tname}_mismatch",
                            f"term {tname}: ora={ov:.6e}, warp={wv:.6e}",
                            de=abs(ov - wv),
                            e_ref=e_ref_ora,
                            f_ref=f_ref_ora,
                        )
                    )
                    break

        # Warp f64 autodiff vs analytical
        if check_autodiff:
            wf64_ad = eval_warp(case, dtype=np.float64, device="cuda:0", autodiff=True)
            ok_ad, de_ad, df_ad, detail_ad = _compare_ef(
                wf64,
                wf64_ad,
                e_atol=1e-9,
                e_rtol=1e-10,
                f_atol=1e-8,
                f_rtol=1e-10,
                e_scale_extra=e_scale,
            )
            if not ok_ad:
                e_ref_ad, f_ref_ad = _ref_scales(wf64, e_scale_extra=e_scale)
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "warp_f64 vs warp_f64_ad",
                        "autodiff_parity",
                        detail_ad,
                        de=de_ad,
                        df=df_ad,
                        e_ref=e_ref_ad,
                        f_ref=f_ref_ad,
                    )
                )

    if check_cpu_warp and case.mode != "verlet":
        wf64_cpu = eval_warp(case, dtype=np.float64, device="cpu", autodiff=False)
        ok_cpu, de_cpu, df_cpu, detail_cpu = _compare_ef(
            wf64, wf64_cpu, e_atol=1e-10, e_rtol=1e-11, f_atol=1e-10, f_rtol=1e-11
        )
        if not ok_cpu:
            e_ref_cpu, f_ref_cpu = _ref_scales(wf64)
            discrepancies.append(
                _triage_discrepancy(
                    case,
                    "warp_f64_cuda vs warp_f64_cpu",
                    "cpu_cuda_parity",
                    detail_cpu,
                    de=de_cpu,
                    df=df_cpu,
                    e_ref=e_ref_cpu,
                    f_ref=f_ref_cpu,
                )
            )

    # 2. `choose_ewald_params` Lean vs Warp parity (for cancelling_charges / ewald)
    if case.mode == "ewald" and case.box is not None and case.rc is not None and case.metadata.get(
        "check_choose_ewald_params"
    ):
        o_p = oracle.choose_ewald_params(
            case.box, case.rc, tol=case.ewald_tol, charges=case.charges, coulomb_const=case.coulomb_const
        )
        w_p = choose_ewald_params(
            case.box, case.rc, tol=case.ewald_tol, charges=case.charges, coulomb_const=case.coulomb_const
        )
        if (
            o_p["kmax"] != w_p.kmax
            or not (math.isfinite(o_p["alpha"]) and math.isfinite(w_p.alpha))
            or abs(o_p["alpha"] - w_p.alpha) > 1e-13 * max(1.0, abs(o_p["alpha"]))
        ):
            alpha_bad = not (math.isfinite(o_p["alpha"]) and math.isfinite(w_p.alpha))
            discrepancies.append(
                _triage_discrepancy(
                    case,
                    "oracle vs warp_choose_ewald_params",
                    "choose_ewald_params_mismatch",
                    (
                        f"{'non-finite ' if alpha_bad else ''}kmax {o_p['kmax']} vs {w_p.kmax}, "
                        f"alpha {o_p['alpha']} vs {w_p.alpha}"
                    ),
                    de=math.inf if alpha_bad else 0.0,
                )
            )

    # 3. `Warp f32` vs `oracle(pos32.astype(f64))` + `lj_fp_bound` + huge-coord wrap bounds
    if (case.mode == "huge_unwrapped" or case.family == "huge_unwrapped") and case.box is not None:
        try:
            wrapped32 = wrap_positions(pos32, case.box, dtype=np.float32, device="cuda:0")
        except (ValueError, TypeError, RuntimeError) as exc:
            discrepancies.append(
                _triage_discrepancy(
                    case,
                    "warp_f32_wrap",
                    "f32_wrap_bounds",
                    f"error: {type(exc).__name__}: {exc}",
                )
            )
        else:
            if not np.all(np.isfinite(wrapped32)):
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "warp_f32_wrap",
                        "f32_wrap_bounds",
                        "non-finite f32 wrap_positions output",
                        dp=math.inf,
                    )
                )
            else:
                for d, L in enumerate(case.box):
                    L32 = float(np.float32(L))
                    if np.any(wrapped32[:, d] < 0.0) or np.any(wrapped32[:, d] >= L32):
                        discrepancies.append(
                            _triage_discrepancy(
                                case,
                                "warp_f32_wrap",
                                "f32_wrap_bounds",
                                f"f32 wrap_positions outside [0, {L32})",
                            )
                        )
                        break
        try:
            d_mi = min_image_displacements(
                pos64, pos64[::-1], case.box, dtype=np.float64, device="cuda:0"
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            discrepancies.append(
                _triage_discrepancy(
                    case,
                    "warp_f64_min_image",
                    "min_image_bounds",
                    f"error: {type(exc).__name__}: {exc}",
                )
            )
        else:
            box_arr = np.asarray(case.box, dtype=np.float64)
            if not np.all(np.isfinite(d_mi)):
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "warp_f64_min_image",
                        "min_image_bounds",
                        "non-finite min_image_displacements output",
                        dp=math.inf,
                    )
                )
            elif np.any(np.abs(d_mi) > 0.5 * box_arr[None, :] + 1e-12):
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "warp_f64_min_image",
                        "min_image_bounds",
                        "min_image_displacements outside [-L/2, L/2]",
                    )
                )

    if case.mode != "verlet":
        pos32_as64 = pos32.astype(np.float64).tolist()
        ora32 = eval_oracle(case, pos_override=pos32_as64)
        wf32 = eval_warp(case, dtype=np.float32, device="cuda:0", pos_override=pos32)
        expect_margin_reject_32 = False
        if (
            case.mode == "lj"
            and case.verlet_method == "verlet"
            and case.box is not None
            and case.rc is not None
        ):
            max_c32 = float(np.max(np.abs(pos32.astype(np.float64)))) if pos32.size else 0.0
            req_delta_32 = certified_delta_round(
                case.box, case.rc, case.r_skin, max_c32, np.float32
            )
            if req_delta_32 > case.r_skin:
                expect_margin_reject_32 = True
                if wf32.error is None or not wf32.error.startswith("ValueError:"):
                    discrepancies.append(
                        _make_discrepancy(
                            case,
                            "oracle_pos32 vs warp_f32",
                            "lj_f32_margin_enforcement",
                            "genuine_bug",
                            (
                                f"expected fail-closed ValueError when certified_delta_round "
                                f"({req_delta_32:.3e}) > r_skin ({case.r_skin:.3e}), "
                                f"got error={wf32.error!r}"
                            ),
                        )
                    )
        if not expect_margin_reject_32:
            e_scale32 = sum(abs(v) for v in ora32.terms.values()) if ora32.terms else 0.0
            f32_e_rtol = 2e-4
            f32_f_rtol = 1e-3 if case.family == "cancelling_charges" else 5e-4
            f32_f_atol = 1e-1 if case.mode == "amber" else 1e-3
            ok32, de32, df32, detail32 = _compare_ef(
                ora32,
                wf32,
                e_atol=1e-2,
                e_rtol=f32_e_rtol,
                f_atol=f32_f_atol,
                f_rtol=f32_f_rtol,
                e_scale_extra=e_scale32,
            )
            if not ok32:
                e_ref32, f_ref32 = _ref_scales(ora32, e_scale_extra=e_scale32)
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "oracle_pos32 vs warp_f32",
                        f"{case.mode}_f32_parity",
                        detail32,
                        de=de32,
                        df=df32,
                        e_ref=e_ref32,
                        f_ref=f_ref32,
                    )
                )
            # Check certified LJ FP bound for non-periodic or f32-safe LJ away from cutoff flips
            if (
                case.mode == "lj"
                and case.box is None
                and ok32
                and case.n_atoms >= 2
                and case.rc is not None
            ):
                pos32_f64 = pos32.astype(np.float64)
                r_min, _ = _min_pair_distances(pos32_f64, None)
                max_c32 = float(np.max(np.abs(pos32_f64))) if pos32_f64.size else 0.0
                if (
                    0.35 * case.sigma <= r_min
                    and max_c32 <= 50.0
                    and wf32.forces is not None
                    and ora32.forces is not None
                ):
                    bound = oracle.lj_fp_bound(
                        r_min * 0.999,
                        max(r_min * 1.001, case.rc),
                        case.sigma,
                        case.eps,
                        "binary32",
                        include_diff_d=True,
                        n_neighbors=max(1, case.n_atoms - 1),
                    )["bound"]
                    obs_norm = float(
                        np.max(
                            np.linalg.norm(
                                np.asarray(wf32.forces) - np.asarray(ora32.forces), axis=1
                            )
                        )
                    )
                    if obs_norm > bound:
                        discrepancies.append(
                            _triage_discrepancy(
                                case,
                                "warp_f32 vs lj_fp_bound",
                                "fp_bound_exceeded",
                                f"obs_norm={obs_norm:.3e} > bound={bound:.3e}",
                                df=obs_norm,
                            )
                        )

    # 4. OpenMM Reference parity
    if case.mode == "ewald" and case.box is not None and case.rc is not None:
        if case.k_mode == "box" and case.include_background and not case.include_dipole:
            omm_res = eval_openmm(case, platform_name="Reference")
            if omm_res.error is not None:
                if not omm_res.error.startswith("openmm_precondition:"):
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs openmm_reference",
                            "ewald_openmm_error",
                            f"error: {omm_res.error}",
                        )
                    )
            else:
                alpha_omm, kmax_omm = ewald_choose_parameters(
                    case.box, case.rc, tol=case.ewald_tol, certified=False
                )
                ora_omm = eval_oracle(case, alpha_override=alpha_omm, kmax_override=kmax_omm)
                e_scale_omm = (
                    sum(abs(v) for v in ora_omm.terms.values()) if ora_omm.terms else 0.0
                )
                ok_omm, de_o, df_o, det_o = _compare_ef(
                    ora_omm,
                    omm_res,
                    e_atol=1e-8,
                    e_rtol=1e-9,
                    f_atol=1e-8,
                    f_rtol=1e-9,
                    e_scale_extra=e_scale_omm,
                )
                if not ok_omm:
                    e_ref_o, f_ref_o = _ref_scales(ora_omm, e_scale_extra=e_scale_omm)
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs openmm_reference",
                            "ewald_openmm_parity",
                            det_o,
                            de=de_o,
                            df=df_o,
                            e_ref=e_ref_o,
                            f_ref=f_ref_o,
                        )
                    )
    elif case.mode == "verlet":
        if not case.wrap_positions:
            omm_res = eval_openmm(case, platform_name="Reference")
            if omm_res.error is not None:
                if not omm_res.error.startswith("openmm_precondition:"):
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs openmm_reference",
                            "verlet_openmm_error",
                            f"error: {omm_res.error}",
                        )
                    )
            elif ora.error is None:
                p_ora = np.asarray(ora.positions, dtype=np.float64)
                v_ora = np.asarray(ora.velocities, dtype=np.float64)
                p_omm = np.asarray(omm_res.positions, dtype=np.float64)
                v_omm = np.asarray(omm_res.velocities, dtype=np.float64)
                f_ora_ok = ora.forces is None or np.all(
                    np.isfinite(np.asarray(ora.forces, dtype=np.float64))
                )
                f_omm_ok = omm_res.forces is None or np.all(
                    np.isfinite(np.asarray(omm_res.forces, dtype=np.float64))
                )
                if not (
                    np.all(np.isfinite(p_ora))
                    and np.all(np.isfinite(v_ora))
                    and np.all(np.isfinite(p_omm))
                    and np.all(np.isfinite(v_omm))
                    and f_ora_ok
                    and f_omm_ok
                ):
                    discrepancies.append(
                        _triage_discrepancy(
                            case,
                            "oracle vs openmm_reference",
                            "verlet_openmm_parity",
                            "non-finite verlet positions/velocities/forces",
                            dp=math.inf,
                            dv=math.inf,
                        )
                    )
                else:
                    dp_o = float(np.max(np.abs(p_ora - p_omm)))
                    dv_o = float(np.max(np.abs(v_ora - v_omm)))
                    if dp_o > 1e-9 or dv_o > 1e-8:
                        discrepancies.append(
                            _triage_discrepancy(
                                case,
                                "oracle vs openmm_reference",
                                "verlet_openmm_parity",
                                f"dp={dp_o:.3e}, dv={dv_o:.3e}",
                                dp=dp_o,
                                dv=dv_o,
                            )
                        )
    else:
        omm_res = eval_openmm(case, platform_name="Reference")
        if omm_res.error is not None:
            if not omm_res.error.startswith("openmm_precondition:"):
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "oracle vs openmm_reference",
                        f"{case.mode}_openmm_error",
                        f"error: {omm_res.error}",
                    )
                )
        else:
            e_scale = sum(abs(v) for v in ora.terms.values()) if ora.terms else 0.0
            ok_omm, de_o, df_o, det_o = _compare_ef(
                ora,
                omm_res,
                e_atol=1e-8,
                e_rtol=1e-9,
                f_atol=1e-8,
                f_rtol=1e-9,
                e_scale_extra=e_scale,
            )
            if not ok_omm:
                e_ref_o, f_ref_o = _ref_scales(ora, e_scale_extra=e_scale)
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "oracle vs openmm_reference",
                        f"{case.mode}_openmm_parity",
                        det_o,
                        de=de_o,
                        df=df_o,
                        e_ref=e_ref_o,
                        f_ref=f_ref_o,
                    )
                )

    # 5. OpenMM OpenCL parity (optional GPU cross-check)
    if opencl and opencl_available() and case.mode in ("lj", "amber", "ewald"):
        ocl_res = eval_openmm(case, platform_name="OpenCL", precision="double")
        if ocl_res.error is not None:
            if not ocl_res.error.startswith("openmm_precondition:"):
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "oracle vs openmm_opencl",
                        f"{case.mode}_opencl_error",
                        f"error: {ocl_res.error}",
                    )
                )
        else:
            ref_cmp = ora
            if case.mode == "ewald" and case.box is not None and case.rc is not None:
                alpha_omm, kmax_omm = ewald_choose_parameters(
                    case.box, case.rc, tol=case.ewald_tol, certified=False
                )
                ref_cmp = eval_oracle(case, alpha_override=alpha_omm, kmax_override=kmax_omm)
            e_scale = sum(abs(v) for v in ref_cmp.terms.values()) if ref_cmp.terms else 0.0
            ok_ocl, de_cl, df_cl, det_cl = _compare_ef(
                ref_cmp,
                ocl_res,
                e_atol=5e-2,
                e_rtol=2e-4,
                f_atol=1e-1,
                f_rtol=5e-4,
                e_scale_extra=e_scale,
            )
            if not ok_ocl:
                e_ref_cl, f_ref_cl = _ref_scales(ref_cmp, e_scale_extra=e_scale)
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "oracle vs openmm_opencl",
                        f"{case.mode}_opencl_parity",
                        det_cl,
                        de=de_cl,
                        df=df_cl,
                        e_ref=e_ref_cl,
                        f_ref=f_ref_cl,
                    )
                )

    # 6. Translation / lattice-shift invariance checks when base_positions provided
    base_pos = case.metadata.get("base_positions")
    transform = case.metadata.get("transform")
    if isinstance(base_pos, list) and case.mode != "verlet":
        invariant = False
        if case.mode == "lj":
            invariant = True
        elif case.mode == "amber":
            invariant = transform == "global"
        elif case.mode == "ewald":
            q_net = sum(case.charges)
            if transform == "global":
                invariant = (not case.include_dipole) or abs(q_net) < 1e-12
            else:
                invariant = case.exc_pbc and (not case.include_dipole)
        if invariant:
            base_res = eval_warp(case, dtype=np.float64, device="cuda:0", pos_override=base_pos)
            ok_inv, de_i, df_i, det_i = _compare_ef(
                base_res, wf64, e_atol=1e-8, e_rtol=1e-9, f_atol=1e-8, f_rtol=1e-9
            )
            if not ok_inv:
                e_scale_inv = (
                    sum(abs(v) for v in base_res.terms.values()) if base_res.terms else 0.0
                )
                e_ref_inv, f_ref_inv = _ref_scales(base_res, e_scale_extra=e_scale_inv)
                discrepancies.append(
                    _triage_discrepancy(
                        case,
                        "warp_f64_invariance",
                        f"{case.mode}_{transform}_invariance",
                        det_i,
                        de=de_i,
                        df=df_i,
                        e_ref=e_ref_inv,
                        f_ref=f_ref_inv,
                    )
                )

    return discrepancies
