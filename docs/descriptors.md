# Descriptor bundle contract (schema 2)

`compute_descriptors(atoms, work, config)` returns `(values, valid, metadata)`.
Rows use `heavy_atom_view(atoms).ids`, sorted stable IDs. Columns are H (Å⁻¹), K
(Å⁻²), APBS potential (kT/e), strict atom SASA (Å²), and Kyte–Doolittle
hydropathy. H/K/potential are valid only for atoms owning SES vertices; missing
slots contain zero and false. SASA and hydropathy are valid for every prepared
heavy atom. `metadata['surface_atom_ids']` records separate SES eligibility for
Task9; descriptor availability is not the surface mask. An exposed heavy atom can
have zero strict SASA while its hydrogen owns SES vertices. This is valid zero,
not missing data. Every family must contain an observed value.

The heavy view retains full prepared records under `full_prepared_atom_records`
and full IDs under `full_prepared_atom_ids`. The original PreparedAtoms remains
unchanged and must be passed to providers and `legacy_features`. Join the latter's
`schema['atom_ids']` to the heavy view IDs explicitly before using its 59 columns.
Hydrogen owners join through their recorded heavy parent, never through position.

## Scientific definitions

SASA uses MDTraj Shrake–Rupley on all prepared atoms as occluders, with an explicit
0.14 nm probe, 960 sphere points, and the frozen elemental radii mapping in
`configs/preparation.json`: H 0.120, C 0.170, N 0.155, O 0.152, S 0.180 nm.
These are the supported MDTraj elemental van der Waals radii, separate from the
CHARMM per-atom PQR/MSMS radii. Unknown elements fail. MDTraj nm² output is
multiplied by 100. Each heavy atom's area is retained without adding hydrogen
area; the legacy SASA feature remains hydrogen-aggregated. An isolated sphere is
checked against 4π(r+probe)² at relative tolerance 1e-6 (float32 roundoff; no
occlusion discretization error for that fixture).

Hydropathy uses the original [Kyte and Doolittle scale, J Mol Biol 157:105–132
(1982)](https://doi.org/10.1016/0022-2836(82)90515-0). The exact 20-residue table
is versioned in preparation configuration and validated against the implementation.
Only canonical `source_residue_name` from the explicit preparation mapping is
used; hydropathy does not infer aliases such as HIE/HID from provider names.

## Bound provider artifacts and caching

Task8 consumes existing provider output and does not generate SES/APBS artifacts.
The later prepare CLI must generate and bind them, or require this explicit
manifest; missing artifacts fail. There are no hardcoded structure paths.
`config['descriptor_artifacts']` is the path to JSON containing:

- `prepared_digest`: `prepared_digest(full_atoms)`, binding stable identities,
  coordinates, charges, radii and preparation records independently of row order;
- `settings`: exact `protonation`, `ses`, and `apbs` configuration blocks;
- `versions`: the versions recorded when these providers generated the artifacts;
- `input_files`: keyed path/sha256 objects for `source_pdb`, `pqr`, `mol2`,
  `radii`, `charges`, `topology`, plus any additional scientific inputs;
- `artifacts`: keyed path/sha256 objects for `vert`, `face`, `dx`, `spheres`.

The generator must record this manifest at generation time against the actual
prepared structure and files. A manifest is provenance supplied by the generator,
not a way to prove arbitrary third-party artifacts were generated honestly.
The sphere sidecar uses Task7's `sphere_index_1based`/`stable_id` schema. Every file
hash is checked on every call, and caller PQR/MOL2 hashes must match. Require
CHARMM and MSMS no automatic radius restart in the primary configuration. No
geometry repair or radius inflation occurs in assembly.

Cache keys hash canonical inputs/configuration/versions, including all manifested
inputs, full prepared digest, manifest, implementation source hashes, NumPy and
actual MDTraj version. The SASA worker separately reports its Python, NumPy and
MDTraj runtime versions under `versions.sasa_worker` and `sasa.worker_runtime`;
worker-only runtime changes invalidate the cache. MDTraj is invoked with a 60-second subprocess limit before
lookup to determine its runtime version; cache hits currently still calculate
SASA. Completed arrays and JSON sidecar publish together by directory rename on
the same filesystem. Interrupted staging directories are never cache entries.
The sidecar contains `metadata_sha256`, hashing the canonical JSON of every field
except that checksum itself. Loads verify this complete checksum before consuming
metadata, then check schema, key, atom IDs, configuration provenance and array
content hash. Schema 2 rejects older sidecars without this integrity field. This
checksum detects corruption; it is not an authenticated signature.
This is atomic visibility, not an fsync-based power-loss durability guarantee.
