# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for the paper *Probing the Geometry of Diffusion Models with the String Method*. It implements the string method (finding transition paths / minimum-energy pathways) on top of pretrained diffusion and stochastic-interpolant models, in both Euclidean space and SE(3) for protein backbones.

## Commands

The package is installed editable into a conda env that also contains BioEmu:

```bash
conda activate diffusion-strings

pytest                                   # full suite (50 tests, ~3s, CPU-only)
pytest tests/test_dynamics_se3.py        # one file
pytest tests/test_so3.py::test_name      # one test
pytest -k reparametrize                  # by name pattern
```

`pyproject.toml` sets `testpaths=["tests"]` and `pythonpath=["."]`, so `pytest` works from the repo root with no extra flags. The `diffusion-strings` env has `bioemu` installed, so adapter tests run there; `bioemu-gpu` is a separate env that also has both packages.

Tests never load real BioEmu *weights*, but `tests/test_bioemu_adapter.py` is split: the field-evaluation tests drive the adapter with a `MockBatch` dataclass mimicking the ChemGraph/`Batch` interface (`.to`, `.replace`, `num_graphs`) and need only torch, while the three cache tests (`test_bioemu_factory_refuses_uncached_embeddings`, `test_prepare_bioemu_embedding_cache_*`) call `prepare_bioemu_embedding_cache` / `bioemu_vector_fields_from_model` for real and therefore **import `bioemu` at runtime**. Those three carry a per-test `pytest.importorskip("bioemu")` so a torch-only env skips them instead of erroring. Prefer the mock path when adding tests — the suite must stay fast and CPU-only.

## Non-obvious constraints

**`tests/test_source_quality.py` enforces a docstring on every function in `diffusion_strings/`** — including private helpers and functions nested inside other functions (it walks the AST with `ast.walk`). Any new function without a docstring fails the suite. Files under `scripts/` and `tests/` are exempt.

**Misspelled public names are load-bearing.** `repametrize` (not `reparametrize`) appears in every `uniform_string_repametrize_*` function, and `reparametrize_kabsh_se3` still says `kabsh` (not `kabsch`). They are the actual API, used across modules and tests. Don't "fix" them opportunistically — a rename touches every call site in `dynamics_se3.py` and the tests, and renaming only the `def` leaves the package unimportable.

**`dynamics.dynamic_string_method_T0_singular` raises `NotImplementedError`** — a deliberate stub. Its SE(3) counterpart in `dynamics_se3.py` *is* implemented.

## Architecture

### Time convention

Everything runs on stochastic-interpolant time: **`t=0` is noise/prior, `t=1` is data**. Diffusion models use the opposite convention, so adapters flip it at the boundary (`from_bioemu.py`: `bioemu_t = 1.0 - t`) and negate the reverse-time probability-flow drift. Inside `diffusion_strings/`, `t` always runs 0→1.

### The `(b, score)` pair

Every model enters the codebase as **two callables produced by one adapter factory**:

- `b` — the drift/velocity field that transports a state from prior to data.
- `score` — ∇log p, which pulls the string toward high-density regions.

Adapters live in `diffusion_strings/adapters/` and are the *only* place that knows about an external model:

- `from_bioemu.py` → `bioemu_vector_fields_from_model()` returns fields with signature `(pos, node_orientations, t, batch=None) -> (pos_component, rot_component)`.
- `from_SiT.py` → `sit_vector_fields_from_model()` / `load_sit_vector_fields()` return fields with signature `(x, t, y=None) -> tensor`.

Both are built with `functools.partial` over a shared implementation, so **`b` and `score` each evaluate the underlying model exactly once per call**. External imports (`bioemu`, `torch_geometric`, `numpy`) are deliberately done *inside* functions so the package imports without those deps installed.

Dynamics functions take the fields as arguments and forward `*field_args, **field_kwargs` down to every call site — that's how per-call context (e.g. a BioEmu `batch=`, a SiT class label `y=`) is threaded through without the dynamics knowing anything about it.

**`reparam_every` sits before `*field_args` in both `pure_string_sampling` signatures, so it occupies a positional slot.** Internal call sites must pass it *positionally* (`..., n_timesteps, 1, *field_args, ...`). Writing `reparam_every=1` next to an unpacked `*field_args` raises `TypeError: got multiple values for argument 'reparam_every'` as soon as `field_args` is non-empty — Python binds unpacked args to positional slots regardless of textual order, so the error is invisible in the no-extra-args tests. The same trap applies to any call that names required parameters as keywords while unpacking `*field_args`.

### Two mirrored dynamics stacks

`dynamics.py` (Euclidean, state = one tensor) and `dynamics_se3.py` (state = a `(translations, rotations)` pair) implement **the same algorithm family with parallel names**:

| Function | Meaning |
|---|---|
| `b_transport` / `pure_string_sampling` | Euler-integrate the string under `b`; the latter reparametrizes as it goes |
| `dynamic_string_method_T0_*` | Zero-temperature: string transported by `b`, with score steps injected |
| `static_string_method_Tfinite` | Finite-temperature at fixed `t`: Voronoi-constrained walkers + principal string update |
| `dynamic_string_method_Tfinite_*` | Finite-temperature transported through time |

The `_singular` vs `_continuous` suffix is the key axis: **`_singular`** spends score effort in concentrated bursts at a few `convergence_times` (weighted by `convergence_weights`); **`_continuous`** spreads it across all timesteps via a per-timestep `schedule` tensor. Both normalize total effort to `gamma_norm` and chop steps to at most `max_algostep` (`_purify_schedule` / `_schedule_to_steps`, duplicated in both modules).

When editing one stack, check whether the change applies to the other — the duplication is intentional, but the two are meant to stay algorithmically in sync.

### Reparametrization is the core invariant

`reparametrization.py` resamples a string to **uniform arc-length spacing**, and it runs after essentially every integration step. Without it, images collapse into the metastable basins at the endpoints.

- `uniform_string_repametrize_rn` / `_so3` / `_se3` are aliases bound to the `_linear` variants at the bottom of the file. A `_cubic` (Hermite) Euclidean variant exists but is not the default — rebinding the alias switches the whole codebase.
- SE(3) arc length is `trans_length + corr_coeff * rot_length`; **`corr_coeff` sets the units-conversion between radians and distance** and is plumbed through every SE(3) dynamics function.
- `_merge_close_points` collapses points whose cumulative spacing falls under `merge_tol * total_length`, which is what keeps degenerate/collapsed strings from producing NaNs. Degenerate cases return early via `_constant_string`.
- `uniform_string_repametrize_se3_linear` **pins the first and last images** after resampling — string endpoints are boundary conditions and must not drift.
- `reparametrize_kabsh_se3` splits a protein string into *shape* (Kabsch-aligned) and *global pose*. **Arc length is measured on the shape string only, and the pose is resampled at those same path parameters** — one parametrization drives both, so each output image stays a single self-consistent point of the input path. (Giving the two strings independent parametrizations pairs the shape of one input image with the pose of another; that was a real bug.) A string whose internal shape never moves has no shape metric and falls back to the pose metric. Use it via `align_index=` in the dynamics functions when global rotation/translation would otherwise dominate the arc length.
- SE(3) interpolation advances **each residue along its own rotation angle** (`rot_thetas`, shape `(T-1, N)`). The aggregate `rot_lengths` norm is the arc-length *metric* only — reusing it as the rotation angle silently corrupts every multi-residue string while single-residue tests still pass.

### Geometry primitives

`so3.py` is exp/log on SO(3), written for **numerical stability at the two singularities**: θ≈0 uses Taylor expansions of `sin θ` and `1-cos θ`, and θ≈π uses `_near_pi_axis`, which recovers the axis from the largest diagonal entry (the skew part vanishes there). If you touch `rotmat_to_generator`, preserve both branches — `tests/test_so3.py` covers them.

`rotate_align.py` is Kabsch alignment in the **row-vector convention: `aligned = moving @ rotation + translation`** (not the more common `R @ x`). Rotations are shape `(T, 3, 3)`, translations `(T, 1, 3)`. Reflections are excluded by sign-correcting the last singular vector.

SE(3) rotational updates are applied in the **body frame on the right**: `R_new = R @ exp(step * rotvec_delta)` (`_apply_se3_step`). Field functions therefore return rotational components as *rotation vectors* shaped like `translations` — i.e. `(..., 3)`, not `(..., 3, 3)`.

### Analytical test bed

`gaussian_mixtures.py` provides Gaussian-mixture interpolants with **closed-form `b`, `score`, `log_prob`, `grad_score`, and `grad_div_score`** — the ground truth for validating dynamics without a neural net. `GMM_itp_rugged` adds a sinusoidal ruggedness term (`k`, `r`) to create controllable barriers. Per-point methods are written scalar-style and vectorized with `torch.vmap` in `prepare_vec_fcts()`; keep new methods in that shape.

## Notebooks and scripts

- `notebooks/bioemu_chignolin_dynamic_se3.ipynb` — the end-to-end reference: wrap BioEmu, init a string from samples, run finite-temperature dynamic SE(3), export PDB/XTC. Needs a CUDA GPU.
- `scripts/bioemu_chignolin_b_only.py` — CLI for pure `b`-transport sampling of chignolin (`GYDPETGTWG`), no string method. Good smoke test for the adapter against a real model.
- `test_chignolin/` — checked-in BioEmu sample outputs (topology, xtc, npz) for chignolin, usable as fixtures.

BioEmu embeddings are cached under sequence-hash filenames. `prepare_bioemu_embedding_cache()` imports user-provided `.npy` files into that canonical layout and, by default, **raises `FileNotFoundError` rather than letting BioEmu generate embeddings in-process** — its AlphaFold/ColabFold path is known to crash with XLA/protobuf errors in some environments. `allow_embedding_generation=True` opts in.
