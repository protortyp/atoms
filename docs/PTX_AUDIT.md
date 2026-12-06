# Compiled CUDA PTX Instruction Audit

Automated instruction-level audit of NVIDIA Warp NVRTC PTX output (`scripts/audit_ptx.py`, `tests/test_ptx_audit.py`) across all 8 core `f32` / `f64` modules (`atoms_lj_*`, `atoms_neighbor_list_*`, `atoms_pbc_*`, `atoms_spme_*`).

## 1. Scope & Extraction Methodology

- **Toolchain:** `warp-lang 1.19.0`, CUDA Toolkit `13.4` (`NVRTC`), Driver `13.0`, RTX 3090 (`sm_86`).
- **PTX headers:** `.version 9.4`, `.target sm_86`, `.address_size 64`, zero `.func` subprograms (all `@wp.func` helpers inlined).
- **Extraction:** `wp.compile_aot_module(mod, module_dir=tmp_dir, arch=target_arch, use_ptx=True)` inside an ephemeral `TemporaryDirectory`. This bypasses `Module.load`'s in-process `execs` cache (which ignores `cuda_output="ptx"` after `.cubin` loads) and avoids host `/usr/bin/cuobjdump` (`CUDA 12.0`), which cannot parse `CUDA 13.4` `.cubin`s.
- **Boundary:** Verifies NVRTC PTX output; `ptxas` PTX-to-SASS lowering (`FFMA`/`DFMA` contraction under `fuse_fp=True`), CUDA drivers, and hardware execution remain outside the TCB (see [docs/TCB.md](TCB.md)).

## 2. Module Audit Matrix (`sm_86`)

| Module | Prec | Size (B) | Lines | `fast_math` / `fuse_fp` | `.approx` | `.ftz` | `div.full` | `rsqrt` | `rcp` (FWD/BWD) | `div.rn` | `fma.rn` | `sqrt.rn` |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| `atoms_lj_f32` | `f32` | 883,343 | 27,466 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 0 | 480 | 1,594 | 0 |
| `atoms_lj_f64` | `f64` | 922,394 | 27,993 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 0 | 1,020 | 1,594 | 0 |
| `atoms_neighbor_list_f32` | `f32` | 507,263 | 15,909 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 1 | 0 | 411 | 3 |
| `atoms_neighbor_list_f64` | `f64` | 532,262 | 16,542 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 1 | 363 | 411 | 3 |
| `atoms_pbc_f32_mul` | `f32` | 110,009 | 2,302 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 0 | 30 | 3 | 0 |
| `atoms_pbc_f64_div` | `f64` | 113,873 | 2,391 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 0 | 39 | 3 | 0 |
| `atoms_spme_f32` | `f32` | 3,048,504 | 90,494 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 0 | 193 | 9,522 | 36 |
| `atoms_spme_f64` | `f64` | 3,184,219 | 87,042 | `False` / `True` | 0 | 0 | 0 | 0 | 0 / 0 | 419 | 10,028 | 44 |

Notes:
- **Subnormals:** `0` `.ftz` modifiers in any module -> IEEE-754 subnormals are preserved in both `f32` (`η = 2^-150`) and `f64` (`η = 2^-1075`) at the PTX level.
- **Reciprocal (`rcp`):** `0` in all forward kernels across all 8 audited modules. The single `rcp.rn` in `atoms_neighbor_list_{f32,f64}` appears solely in `check_displacement_kernel_..._backward` (adjoint of `wp.sqrt`).
- **SPME external/bonded scope:** `cuFFT` (`libcufft.so.11`) 3D FFT routines, `CUB` radix sort, and the separate water angle/bond module (`atoms_spme_water_bonded_{f32,f64}`, which uses `wp.acos`) sit outside this AOT PTX audit and are explicitly tracked in the unverified execution TCB ([docs/TCB.md](TCB.md)).

## 3. Instruction & Schedule Correspondence (`LJFloatError.lean` & `NeighborList.lean`)

| Source Expression | Emitted PTX Sequence (`{f32,f64}`) | Formal Lean Correspondence |
|---|---|---|
| `min_image1d` (`pbc.py:287, 293`) | `f32`: `mul(dx, inv_L)`; `f64`: `div.rn.f64(dx, L)`; `wp.round` -> `copysign` + `add.rz` + `cvt.rzi` | `NeighborList.lean` (`CellPerturbBound`), `LJFloatError.lean` (`r_d`) |
| `r2 = wp.dot(d, d)` (`lj.py:288`, `neighbor_list.py:652`) | `mul(d.y, d.y)` -> `fma.rn(d.x, d.x, y2)` -> `fma.rn(d.z, d.z, xy2)` | `mixedError_r2_fma_yxz` (`LJFloatError.lean`) |
| `lj_pair_force_coeff` (`lj.py:250-255`) | `div.rn(sig2, r2)` -> `mul(sr2, sr2)` -> `mul(sr2, sr4)` -> `mul(sr6, sr6)` -> `fma.rn(sr6, sr6, sr12)` -> `sub(two_sr12, sr6)` -> `div.rn(mul(eps, 24), r2)` -> `mul(pref, t)` | `ljPairForcePtx`, `IsLJPairCoeffEval`, `ljPairForcePtx_error` (`ljForceErrorBound` unchanged) |
| `fi = fi - coeff * d` (`lj.py:291, 373, 521`) | PTX: sequential `mul(d.k, coeff)` + `sub(fi.k, tmp)` with `st.global` post-loop; `fuse_fp=True` allows `ptxas` SASS `FFMA`/`DFMA` (`fma.rn(-coeff, d.k, fi.k)`) | `IsLJAccumStep`, `ljTotalForceAccum_error`, `ljTotalForceFma_error`, `ljTotalForceSubMul_error` (`ljMultiForceErrorBound` unchanged) |
| `*_energy_kernel` (`lj.py:310, 412, 529`) | Forward AD kernels (`naive_energy_kernel`, `cell_energy_kernel`, `verlet_energy_kernel`): `wp.dot` FMA chain, `div.rn`, `wp.round` (`add.rz`+`cvt.rzi`), `atom.add` reduction | `LJFloatError.lean` (`r2`, `sr2`), `PBC.lean` |
| `check_displacement_kernel` (`neighbor_list.py:766`) | `min_image_vec3` -> `wp.dot` -> `sqrt.rn.{f32,f64}` -> `setp.leu` | `NeighborList.lean` (`verletReuse_complete_of_maxDisp`) |
| `max_abs_coord_kernel` (`neighbor_list.py`) | `abs.{f32,f64}` -> NaN guard -> `max.{f32,f64}` -> `atom.global.cas.{b32,b64}` (no `div.rn`) | `NeighborList.lean` (`certifiedDeltaRound` `X_max`) |
| `wrap1d` / `cell_1d` (`pbc.py:268, 312`) | `div.rn` -> `cvt.rmi` (`floor`) -> `mul` -> `sub` -> `cvt.rzi.s32` (`cell_1d`) | `PBC.lean`, `CellList.lean` |
| `spme_spread_kernel`, `spme_gather_kernel`, `spce_mol_verlet_real_lj`, `spce_spread_mol_o5`, `spce_gather_fast_o5` (`spme.py`) | Zero `.approx`/`.ftz`/`div.full`/`rsqrt`/`rcp`; IEEE `div.rn`, `sqrt.rn`, `fma.rn` dot chains & Horner B-spline/Hermite `H(r^2)` evaluation, warp `__shfl_down_sync` reduction, register-only molecule-combined spread | `ForceField/SPME.lean` (exact-$\mathbb{R}$ B-spline & gather $F = -\nabla U$), `NeighborList.lean` (`certifiedDeltaRound` Verlet NL) |

## 4. Reproducibility

```bash
uv run python scripts/audit_ptx.py --markdown
uv run pytest tests/test_ptx_audit.py -v
```
