"""Domain-aware counterexample minimizer (`shrink_case`) for `FuzzCase`."""

from __future__ import annotations

import math
from collections.abc import Callable

from tests.fuzz.schema import FuzzCase, ShrinkResult


def _tag_prefix(tag: str) -> str:
    return tag.split(":", 1)[0]


def _drop_atoms(case: FuzzCase, keep_indices: list[int]) -> FuzzCase:
    """Return a copy of `case` keeping only `keep_indices`, remapping topology indices."""
    idx_map = {old: new for new, old in enumerate(keep_indices)}
    cand = case.clone()
    cand.positions = [cand.positions[i] for i in keep_indices]
    if cand.ref_positions is not None and len(cand.ref_positions) == case.n_atoms:
        cand.ref_positions = [cand.ref_positions[i] for i in keep_indices]
    if cand.velocities is not None and len(cand.velocities) == case.n_atoms:
        cand.velocities = [cand.velocities[i] for i in keep_indices]
    if len(cand.charges) == case.n_atoms:
        cand.charges = [cand.charges[i] for i in keep_indices]
    if len(cand.sigmas) == case.n_atoms:
        cand.sigmas = [cand.sigmas[i] for i in keep_indices]
    if len(cand.epsilons) == case.n_atoms:
        cand.epsilons = [cand.epsilons[i] for i in keep_indices]
    if len(cand.masses) == case.n_atoms:
        cand.masses = [cand.masses[i] for i in keep_indices]

    base_pos = cand.metadata.get("base_positions")
    if isinstance(base_pos, list) and len(base_pos) == case.n_atoms:
        cand.metadata["base_positions"] = [base_pos[i] for i in keep_indices]

    cand.bonds = [
        (idx_map[i], idx_map[j], r0, k)
        for i, j, r0, k in cand.bonds
        if i in idx_map and j in idx_map
    ]
    cand.angles = [
        (idx_map[i], idx_map[j], idx_map[k], t0, kt)
        for i, j, k, t0, kt in cand.angles
        if i in idx_map and j in idx_map and k in idx_map
    ]
    cand.dihedrals = [
        (idx_map[i], idx_map[j], idx_map[k], idx_map[l_idx], n, ph, kp)
        for i, j, k, l_idx, n, ph, kp in cand.dihedrals
        if i in idx_map and j in idx_map and k in idx_map and l_idx in idx_map
    ]
    cand.exclusions = [
        (idx_map[i], idx_map[j])
        for i, j in cand.exclusions
        if i in idx_map and j in idx_map
    ]
    cand.pairs14 = [
        (idx_map[i], idx_map[j])
        for i, j in cand.pairs14
        if i in idx_map and j in idx_map
    ]
    return cand


def _shrink_sequence(
    items: list,
    build_cand: Callable[[list], FuzzCase],
    try_accept: Callable[[FuzzCase], bool],
    min_len: int = 0,
) -> tuple[list, bool]:
    """Delta-debugging (`ddmin`-style chunk drop + single-item drop) over a list field."""
    current = list(items)
    changed = False
    if len(current) <= min_len:
        return current, False

    # Try dropping everything first when min_len == 0.
    if min_len == 0 and current and try_accept(build_cand([])):
        return [], True

    n_chunks = 2
    while len(current) > min_len and n_chunks <= len(current):
        chunk_size = max(1, math.ceil(len(current) / n_chunks))
        made_progress = False
        start = 0
        while start < len(current):
            end = min(len(current), start + chunk_size)
            candidate_list = current[:start] + current[end:]
            if len(candidate_list) >= min_len and try_accept(build_cand(candidate_list)):
                current = candidate_list
                changed = True
                made_progress = True
                break
            start = end
        if made_progress:
            n_chunks = 2
        else:
            if n_chunks >= len(current):
                break
            n_chunks = min(len(current), n_chunks * 2)

    # Final single-element sweep.
    idx = len(current) - 1
    while idx >= 0 and len(current) > min_len:
        candidate_list = current[:idx] + current[idx + 1 :]
        if try_accept(build_cand(candidate_list)):
            current = candidate_list
            changed = True
        idx -= 1

    return current, changed


def shrink_case(
    case: FuzzCase,
    predicate: Callable[[FuzzCase], str | None],
    *,
    max_evals: int = 400,
    same_tag: bool = True,
) -> ShrinkResult:
    """Minimize `case` while preserving failure predicate (`predicate(cand) is not None`)."""
    base_tag = predicate(case)
    if base_tag is None:
        raise ValueError("shrink_case called on a passing FuzzCase (predicate returned None).")
    base_prefix = _tag_prefix(base_tag)

    best = case.clone()
    best_tag = base_tag
    evals = 1
    steps = 0
    seen: set[str] = {best.to_json(canonical=True)}

    def try_accept(cand: FuzzCase) -> bool:
        nonlocal best, best_tag, evals, steps
        if evals >= max_evals:
            return False
        key = cand.to_json(canonical=True)
        if key in seen:
            return False
        seen.add(key)
        evals += 1
        tag = predicate(cand)
        if tag is None:
            return False
        if same_tag and _tag_prefix(tag) != base_prefix:
            return False
        best = cand
        best_tag = tag
        steps += 1
        return True

    def min_atoms_for(c: FuzzCase) -> int:
        return 2 if c.n_atoms >= 2 else 1

    # Iterative fixpoint across structural, topology, coordinate, and scalar passes.
    for _pass in range(4):
        if evals >= max_evals:
            break
        progress = False

        # 1. Atom reduction via ddmin + single-atom drop (remapping bonded/exclusion indices).
        if best.n_atoms > min_atoms_for(best):
            indices = list(range(best.n_atoms))
            snapshot = best.clone()

            def _build_from_indices(keep: list[int], base: FuzzCase = snapshot) -> FuzzCase:
                return _drop_atoms(base, keep)

            _, dropped = _shrink_sequence(
                indices,
                _build_from_indices,
                try_accept,
                min_len=min_atoms_for(best),
            )
            progress = progress or dropped

        # 2. Topology term pruning (bonds, angles, dihedrals, exclusions, pairs14).
        for field_name in ("bonds", "angles", "dihedrals", "exclusions", "pairs14"):
            items = list(getattr(best, field_name))
            if not items or evals >= max_evals:
                continue

            def _build_term(sub: list, fname: str = field_name) -> FuzzCase:
                cand = best.clone()
                setattr(cand, fname, sub)
                return cand

            _, pruned = _shrink_sequence(items, _build_term, try_accept, min_len=0)
            progress = progress or pruned

        # 3. Verlet n_steps binary shrinking toward 1.
        if best.mode == "verlet" and best.n_steps > 1 and evals < max_evals:
            lo, hi = 1, best.n_steps
            while lo < hi and evals < max_evals:
                mid = (lo + hi) // 2
                cand = best.clone()
                cand.n_steps = mid
                if try_accept(cand):
                    hi = mid
                    progress = True
                else:
                    lo = mid + 1

        # 4. Coordinate & lattice-shift simplification.
        if best.box is not None and evals < max_evals:
            box = best.box
            # Try wrapping all atoms modulo box first.
            cand = best.clone()
            cand.positions = [[x % L for x, L in zip(row, box, strict=True)] for row in cand.positions]
            if try_accept(cand):
                progress = True
            else:
                # Halve integer lattice shifts per atom.
                for i in range(best.n_atoms):
                    for d in range(3):
                        if evals >= max_evals:
                            break
                        L = box[d]
                        m_shift = math.floor(best.positions[i][d] / L)
                        while m_shift != 0 and evals < max_evals:
                            half_m = 0 if abs(m_shift) == 1 else m_shift // 2
                            cand_h = best.clone()
                            cand_h.positions[i][d] = (best.positions[i][d] - m_shift * L) + half_m * L
                            if try_accept(cand_h):
                                progress = True
                                m_shift = half_m
                            else:
                                break

        # Zero individual coordinate components and round coordinates.
        for i in range(best.n_atoms):
            for d in range(3):
                if evals >= max_evals:
                    break
                if best.positions[i][d] != 0.0:
                    cand = best.clone()
                    cand.positions[i][d] = 0.0
                    if try_accept(cand):
                        progress = True
        for prec in (1, 3, 6):
            if evals >= max_evals:
                break
            cand = best.clone()
            cand.positions = [[round(x, prec) for x in row] for row in cand.positions]
            if try_accept(cand):
                progress = True

        # 5. Scalar / parameter simplification.
        for i in range(best.n_atoms):
            if evals >= max_evals:
                break
            if i < len(best.charges) and best.charges[i] != 0.0:
                cand = best.clone()
                cand.charges[i] = 0.0
                if try_accept(cand):
                    progress = True
            if i < len(best.epsilons) and best.epsilons[i] != 0.0:
                cand = best.clone()
                cand.epsilons[i] = 0.0
                if try_accept(cand):
                    progress = True
            if i < len(best.masses) and best.masses[i] != 1.0:
                cand = best.clone()
                cand.masses[i] = 1.0
                if try_accept(cand):
                    progress = True
            if (
                best.velocities is not None
                and i < len(best.velocities)
                and any(v != 0.0 for v in best.velocities[i])
            ):
                cand = best.clone()
                assert cand.velocities is not None
                cand.velocities[i] = [0.0, 0.0, 0.0]
                if try_accept(cand):
                    progress = True

        for flag_name in ("shifted", "include_dipole", "exc_pbc", "wrap_positions"):
            if evals >= max_evals:
                break
            if getattr(best, flag_name) is True:
                cand = best.clone()
                setattr(cand, flag_name, False)
                if try_accept(cand):
                    progress = True

        if not progress:
            break

    return ShrinkResult(
        original=case,
        minimal=best,
        failure_tag=best_tag,
        evals=evals,
        steps=steps,
    )
