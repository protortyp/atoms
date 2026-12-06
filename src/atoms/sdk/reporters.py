"""Simulation state snapshots and trajectory/logging reporters for the `atoms` SDK."""

from __future__ import annotations

import operator
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np

from atoms.sdk.io import (
    _parse_xyz_comment_metadata,
    _read_xyz_with_comments,
    read_pdb_trajectory,
    write_pdb,
    write_xyz,
)

_SUPPORTED_TRAJ_SUFFIXES = frozenset({".xyz", ".pdb", ".npz"})


def _validate_interval(interval: Any) -> int:
    if isinstance(interval, (bool, np.bool_)):
        raise TypeError("interval must be an integer, not bool.")
    val = int(operator.index(interval))
    if val < 1:
        raise ValueError(f"interval must be >= 1, got {val}.")
    return val


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean, got {type(val).__name__}.")
    return bool(val)


@dataclass
class SimulationState:
    """Instantaneous host snapshot of a `Simulation` in native units (nm, ps, kJ/mol, K)."""

    step: int
    time_ps: float
    positions: np.ndarray
    velocities: np.ndarray
    forces: np.ndarray
    potential_energy: float | None
    kinetic_energy: float
    total_energy: float | None
    temperature_k: float
    box: tuple[float, float, float] | None
    elements: tuple[str, ...] | None = None
    names: tuple[str, ...] | None = None
    residue_names: tuple[str, ...] | None = None
    residue_ids: tuple[int, ...] | None = None
    chain_ids: tuple[str, ...] | None = None
    image_flags: np.ndarray | None = None

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])

    @property
    def unwrapped_positions(self) -> np.ndarray:
        """Continuous unwrapped atomic positions `(N, 3)` in nm (`positions + image_flags * box`)."""
        if self.image_flags is not None and self.box is not None:
            box_arr = np.asarray(self.box, dtype=np.float64)
            return (
                self.positions.astype(np.float64, copy=False)
                + self.image_flags.astype(np.float64) * box_arr
            )
        return self.positions

    def __repr__(self) -> str:
        e_pot = f"{self.potential_energy:.2f}" if self.potential_energy is not None else "None"
        return (
            f"SimulationState(step={self.step}, time_ps={self.time_ps:.4f}, "
            f"n_atoms={self.n_atoms}, T={self.temperature_k:.2f} K, "
            f"E_pot={e_pot}, E_kin={self.kinetic_energy:.2f} kJ/mol)"
        )


@dataclass
class Trajectory:
    """Loaded MD trajectory in native units (nm, ps, kJ/mol, K)."""

    steps: np.ndarray | None
    times_ps: np.ndarray | None
    positions: np.ndarray
    velocities: np.ndarray | None = None
    forces: np.ndarray | None = None
    potential_energies: np.ndarray | None = None
    kinetic_energies: np.ndarray | None = None
    temperatures_k: np.ndarray | None = None
    box: tuple[float, float, float] | None = None
    elements: tuple[str, ...] | None = None
    image_flags: np.ndarray | None = None

    @property
    def n_frames(self) -> int:
        return int(self.positions.shape[0])

    def __len__(self) -> int:
        return self.n_frames

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[1]) if self.positions.ndim == 3 else 0

    @property
    def unwrapped_positions(self) -> np.ndarray:
        """Continuous unwrapped trajectory positions `(F, N, 3)` in nm (`positions + image_flags * box`)."""
        if self.image_flags is not None and self.box is not None:
            box_arr = np.asarray(self.box, dtype=np.float64)
            return (
                self.positions.astype(np.float64, copy=False)
                + self.image_flags.astype(np.float64) * box_arr
            )
        return self.positions

    def __repr__(self) -> str:
        box_s = (
            f"({self.box[0]:.3f}, {self.box[1]:.3f}, {self.box[2]:.3f}) nm"
            if self.box is not None
            else "None"
        )
        return (
            f"Trajectory(n_frames={self.n_frames}, n_atoms={self.n_atoms}, "
            f"box={box_s}, has_velocities={self.velocities is not None}, "
            f"has_forces={self.forces is not None})"
        )


def load_trajectory(path: str | Path) -> Trajectory:
    """Load a trajectory from a `.npz`, `.xyz`, or `.pdb` file in native nm/ps/kJ/mol units."""
    src = Path(path)
    suffix = src.suffix.lower()
    if suffix == ".npz":
        with np.load(src, allow_pickle=False) as data:
            if "positions" not in data:
                raise ValueError(f"Trajectory archive {src} is missing 'positions'.")
            positions = np.ascontiguousarray(data["positions"])
            if positions.ndim == 2:
                positions = np.ascontiguousarray(positions[None, :, :])
            elif positions.ndim != 3 or positions.shape[2] != 3:
                raise ValueError(
                    f"Expected positions of shape (F, N, 3) in {src}, got {positions.shape}."
                )
            steps = np.array(data["steps"], copy=True) if "steps" in data else None
            times_ps = np.array(data["times_ps"], copy=True) if "times_ps" in data else None
            velocities = np.array(data["velocities"], copy=True) if "velocities" in data else None
            forces = np.array(data["forces"], copy=True) if "forces" in data else None
            potential_energies = (
                np.array(data["potential_energies"], copy=True)
                if "potential_energies" in data
                else None
            )
            kinetic_energies = (
                np.array(data["kinetic_energies"], copy=True)
                if "kinetic_energies" in data
                else None
            )
            if "temperatures_k" in data:
                temperatures_k: np.ndarray | None = np.array(data["temperatures_k"], copy=True)
            elif "temperatures" in data:
                temperatures_k = np.array(data["temperatures"], copy=True)
            else:
                temperatures_k = None
            box: tuple[float, float, float] | None = None
            if "box" in data:
                raw_box = np.asarray(data["box"], dtype=np.float64)
                if raw_box.shape != (3,):
                    raise ValueError(f"Expected box of shape (3,) in {src}, got {raw_box.shape}.")
                box = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]))
            elements: tuple[str, ...] | None = None
            if "elements" in data:
                elements = tuple(str(x) for x in data["elements"].tolist())
            image_flags = (
                np.array(data["image_flags"], copy=True) if "image_flags" in data else None
            )
        return Trajectory(
            steps=steps,
            times_ps=times_ps,
            positions=positions,
            velocities=velocities,
            forces=forces,
            potential_energies=potential_energies,
            kinetic_energies=kinetic_energies,
            temperatures_k=temperatures_k,
            box=box,
            elements=elements,
            image_flags=image_flags,
        )
    if suffix == ".xyz":
        pos, elems, box, comments = _read_xyz_with_comments(src)
        steps, times_ps, potential_energies = _parse_xyz_comment_metadata(comments)
        return Trajectory(
            steps=steps,
            times_ps=times_ps,
            positions=pos,
            potential_energies=potential_energies,
            box=box,
            elements=tuple(elems),
        )
    if suffix == ".pdb":
        pos, elems, box = read_pdb_trajectory(src)
        return Trajectory(
            steps=None,
            times_ps=None,
            positions=pos,
            box=box,
            elements=tuple(elems),
        )
    raise ValueError(
        f"Unsupported trajectory extension {src.suffix!r}; "
        f"expected one of {sorted(_SUPPORTED_TRAJ_SUFFIXES)}."
    )


@runtime_checkable
class Reporter(Protocol):
    """Protocol for periodic simulation observers invoked every `interval` steps."""

    interval: int

    def report(self, state: SimulationState) -> None: ...


class StateLogger:
    """Tabular stdout/stream reporter printing energy, temperature, and throughput."""

    def __init__(self, interval: int = 100, stream: Any = None) -> None:
        self.interval: int = _validate_interval(interval)
        self.needs_potential: bool = True
        self._stream = stream
        self._header_printed: bool = False
        self._prev_wall: float = time.perf_counter()
        self._prev_time_ps: float = 0.0

    def reset_timer(self, time_ps: float | None = None) -> None:
        """Reset wall-clock reference used for per-interval `ns_per_day` reporting."""
        self._prev_wall = time.perf_counter()
        if time_ps is not None:
            self._prev_time_ps = float(time_ps)

    def on_step_start(self, time_ps: float | None = None) -> None:
        """Hook invoked at the start of `Simulation.step()` to exclude pre-step overhead."""
        self.reset_timer(time_ps=time_ps)

    def report(self, state: SimulationState) -> None:
        out = self._stream if self._stream is not None else sys.stdout
        if not self._header_printed:
            out.write(
                f"{'step':>10s} {'time_ps':>10s} {'E_pot':>14s} {'E_kin':>14s} "
                f"{'E_tot':>14s} {'T_K':>10s} {'ns_per_day':>12s}\n"
            )
            self._header_printed = True

        now = time.perf_counter()
        dt_wall = now - self._prev_wall
        dt_ps = state.time_ps - self._prev_time_ps
        # 1 ps/s == 86400 ps/day == 86.4 ns/day.
        ns_per_day = (dt_ps * 86.4 / dt_wall) if (dt_wall > 0.0 and dt_ps > 0.0) else 0.0
        self._prev_wall = now
        self._prev_time_ps = state.time_ps

        e_pot_str = f"{state.potential_energy:14.4f}" if state.potential_energy is not None else f"{'N/A':>14s}"
        e_tot_str = f"{state.total_energy:14.4f}" if state.total_energy is not None else f"{'N/A':>14s}"
        out.write(
            f"{state.step:10d} {state.time_ps:10.4f} {e_pot_str} "
            f"{state.kinetic_energy:14.4f} {e_tot_str} "
            f"{state.temperature_k:10.2f} {ns_per_day:12.2f}\n"
        )
        flush = getattr(out, "flush", None)
        if callable(flush):
            flush()

    def close(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"StateLogger(interval={self.interval})"


class TrajectoryReporter:
    """In-memory and optional `.xyz`/`.pdb`/`.npz` trajectory recorder."""

    def __init__(
        self,
        interval: int = 100,
        path: str | Path | None = None,
        *,
        elements: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        residue_names: Sequence[str] | None = None,
        residue_ids: Sequence[int] | None = None,
        chain_ids: Sequence[str] | None = None,
        include_potential: bool = True,
        save_velocities: bool = True,
        save_forces: bool = True,
        in_memory: bool | None = None,
    ) -> None:
        self.interval: int = _validate_interval(interval)
        self.path: Path | None = Path(path) if path is not None else None
        self._suffix: str = ""
        if self.path is not None:
            self._suffix = self.path.suffix.lower()
            if self._suffix not in _SUPPORTED_TRAJ_SUFFIXES:
                raise ValueError(
                    f"Unsupported trajectory extension {self.path.suffix!r}; "
                    f"expected one of {sorted(_SUPPORTED_TRAJ_SUFFIXES)}."
                )
        self.needs_potential: bool = _validate_bool(include_potential, "include_potential")
        self.save_velocities: bool = _validate_bool(save_velocities, "save_velocities")
        self.save_forces: bool = _validate_bool(save_forces, "save_forces")
        if in_memory is None:
            self.in_memory: bool = self.path is None or self._suffix == ".npz"
        else:
            self.in_memory = _validate_bool(in_memory, "in_memory")
            if self._suffix == ".npz" and not self.in_memory:
                raise ValueError("in_memory=False is not supported for .npz output.")

        self._elements: tuple[str, ...] | None = tuple(elements) if elements is not None else None
        self._names: tuple[str, ...] | None = tuple(names) if names is not None else None
        self._residue_names: tuple[str, ...] | None = (
            tuple(residue_names) if residue_names is not None else None
        )
        self._residue_ids: tuple[int, ...] | None = (
            tuple(int(operator.index(r)) for r in residue_ids)
            if residue_ids is not None
            else None
        )
        self._chain_ids: tuple[str, ...] | None = (
            tuple(chain_ids) if chain_ids is not None else None
        )
        self._resolved_elements: tuple[str, ...] | None = None
        self._box: tuple[float, float, float] | None = None
        self.steps: list[int] = []
        self.times_ps: list[float] = []
        self.positions: list[np.ndarray] = []
        self.velocities: list[np.ndarray] = []
        self.forces: list[np.ndarray] = []
        self.image_flags: list[np.ndarray] = []
        self.potential_energies: list[float | None] = []
        self.kinetic_energies: list[float] = []
        self.temperatures: list[float] = []
        self._streamed_frames: int = 0
        self.frame_count: int = 0
        self._dirty_npz: bool = False

    @property
    def elements(self) -> tuple[str, ...] | None:
        return self._elements if self._elements is not None else self._resolved_elements

    @property
    def temperatures_k(self) -> list[float]:
        return self.temperatures

    def __len__(self) -> int:
        return self.frame_count

    def __repr__(self) -> str:
        path_s = repr(str(self.path)) if self.path is not None else "None"
        return (
            f"TrajectoryReporter(interval={self.interval}, frames={self.frame_count}, "
            f"path={path_s}, in_memory={self.in_memory})"
        )

    def report(self, state: SimulationState) -> None:
        pos_copy = np.array(state.positions, copy=True)
        resolved_elements = self._elements if self._elements is not None else state.elements
        resolved_names = self._names if self._names is not None else state.names
        resolved_residue_names = (
            self._residue_names if self._residue_names is not None else state.residue_names
        )
        resolved_residue_ids = (
            self._residue_ids if self._residue_ids is not None else state.residue_ids
        )
        resolved_chain_ids = (
            self._chain_ids if self._chain_ids is not None else state.chain_ids
        )
        if self._elements is None and resolved_elements is not None:
            self._resolved_elements = resolved_elements
        if state.box is not None:
            self._box = tuple(float(x) for x in state.box)  # type: ignore[assignment]

        self.frame_count += 1
        if self.in_memory:
            self.steps.append(int(state.step))
            self.times_ps.append(float(state.time_ps))
            self.positions.append(pos_copy)
            if self.save_velocities:
                self.velocities.append(np.array(state.velocities, copy=True))
            if self.save_forces:
                self.forces.append(np.array(state.forces, copy=True))
            if state.image_flags is not None:
                self.image_flags.append(np.array(state.image_flags, copy=True))
            self.potential_energies.append(
                None if state.potential_energy is None else float(state.potential_energy)
            )
            self.kinetic_energies.append(float(state.kinetic_energy))
            self.temperatures.append(float(state.temperature_k))

        if self.path is None:
            return

        if self._suffix == ".xyz":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            comment = f"step={state.step} time_ps={state.time_ps:.6f}"
            if state.potential_energy is not None:
                comment += f" E_pot={state.potential_energy:.6f}"
            write_xyz(
                self.path,
                pos_copy,
                elements=resolved_elements,
                box=state.box,
                comment=comment,
                append=(self._streamed_frames > 0),
            )
            self._streamed_frames += 1
        elif self._suffix == ".pdb":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_pdb(
                self.path,
                pos_copy,
                names=resolved_names,
                elements=resolved_elements,
                residue_names=resolved_residue_names,
                residue_ids=resolved_residue_ids,
                chain_ids=resolved_chain_ids,
                box=state.box,
                model=self._streamed_frames + 1,
                append=(self._streamed_frames > 0),
            )
            self._streamed_frames += 1
        elif self._suffix == ".npz":
            self._dirty_npz = True

    def to_trajectory(self) -> Trajectory:
        """Convert recorded in-memory frames into a stacked `Trajectory`."""
        if not self.in_memory and self._streamed_frames > 0:
            raise RuntimeError(
                "TrajectoryReporter was configured with in_memory=False; frames were streamed "
                "to disk and are not retained in memory for to_trajectory() "
                "(use load_trajectory(reporter.path) instead)."
            )
        pos_arr = (
            np.stack(self.positions, axis=0)
            if self.positions
            else np.empty((0, 0, 3), dtype=np.float64)
        )
        vel_arr: np.ndarray | None = None
        if self.save_velocities:
            vel_arr = (
                np.stack(self.velocities, axis=0)
                if self.velocities
                else np.empty((0, 0, 3), dtype=np.float64)
            )
        frc_arr: np.ndarray | None = None
        if self.save_forces:
            frc_arr = (
                np.stack(self.forces, axis=0)
                if self.forces
                else np.empty((0, 0, 3), dtype=np.float64)
            )
        img_arr: np.ndarray | None = (
            np.stack(self.image_flags, axis=0).astype(np.int64, copy=False)
            if self.image_flags
            else None
        )
        pe_arr = np.array(
            [np.nan if e is None else e for e in self.potential_energies],
            dtype=np.float64,
        )
        return Trajectory(
            steps=np.array(self.steps, dtype=np.int64),
            times_ps=np.array(self.times_ps, dtype=np.float64),
            positions=pos_arr,
            velocities=vel_arr,
            forces=frc_arr,
            potential_energies=pe_arr,
            kinetic_energies=np.array(self.kinetic_energies, dtype=np.float64),
            temperatures_k=np.array(self.temperatures, dtype=np.float64),
            box=self._box,
            elements=self.elements,
            image_flags=img_arr,
        )

    def save(self, path: str | Path | None = None) -> Path:
        """Write recorded trajectory arrays atomically to a compressed `.npz` archive."""
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("No output path specified for TrajectoryReporter.save().")
        if not self.in_memory and self._streamed_frames > 0:
            raise RuntimeError(
                "TrajectoryReporter was configured with in_memory=False; frames were streamed "
                "to disk and are not retained in memory for save()."
            )
        target.parent.mkdir(parents=True, exist_ok=True)

        pos_arr = (
            np.stack(self.positions, axis=0)
            if self.positions
            else np.empty((0, 0, 3), dtype=np.float64)
        )
        pe_arr = np.array(
            [np.nan if e is None else e for e in self.potential_energies],
            dtype=np.float64,
        )
        payload: dict[str, np.ndarray] = {
            "steps": np.array(self.steps, dtype=np.int64),
            "times_ps": np.array(self.times_ps, dtype=np.float64),
            "positions": pos_arr,
            "potential_energies": pe_arr,
            "kinetic_energies": np.array(self.kinetic_energies, dtype=np.float64),
            "temperatures": np.array(self.temperatures, dtype=np.float64),
        }
        if self.save_velocities:
            payload["velocities"] = (
                np.stack(self.velocities, axis=0)
                if self.velocities
                else np.empty((0, 0, 3), dtype=np.float64)
            )
        if self.save_forces:
            payload["forces"] = (
                np.stack(self.forces, axis=0)
                if self.forces
                else np.empty((0, 0, 3), dtype=np.float64)
            )
        if self.image_flags:
            payload["image_flags"] = np.stack(self.image_flags, axis=0).astype(
                np.int64, copy=False
            )
        if self._box is not None:
            payload["box"] = np.asarray(self._box, dtype=np.float64)
        elems = self.elements
        if elems is not None:
            payload["elements"] = np.asarray(elems, dtype=str)

        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.stem}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, **payload)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        if self.path is not None and target == self.path:
            self._dirty_npz = False
        return target

    def flush(self) -> None:
        """Persist buffered `.npz` frames atomically if new frames were recorded."""
        if self.path is not None and self._suffix == ".npz" and self._dirty_npz:
            self.save(self.path)

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class CallbackReporter:
    """Reporter invoking a user callback every `interval` steps."""

    def __init__(
        self,
        interval: int,
        fn: Callable[[SimulationState], None],
        *,
        needs_potential: bool = True,
    ) -> None:
        self.interval: int = _validate_interval(interval)
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}.")
        self.needs_potential: bool = _validate_bool(needs_potential, "needs_potential")
        self.fn = fn

    def report(self, state: SimulationState) -> None:
        self.fn(state)

    def close(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        fn_name = getattr(self.fn, "__name__", type(self.fn).__name__)
        return f"CallbackReporter(interval={self.interval}, fn={fn_name})"


__all__ = [
    "CallbackReporter",
    "Reporter",
    "SimulationState",
    "StateLogger",
    "Trajectory",
    "TrajectoryReporter",
    "load_trajectory",
]
