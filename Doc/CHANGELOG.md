# NPSAT development log

Add the newest change first. Include the date, reason, affected files,
compatibility, verification results and remaining work.

## 2026-12-19 - Direct FEM velocity sampling for Ichnos

Restore the original v1 velocity formula, -K grad(h), directly at the
final physical mesh's Gauss points. Remove RT0 reconstruction and
Ichnos_face_mode from v1 options. One or eight samples per 3D cell correspond
to Gauss orders one and two, preserving the v2 sample-count convention.
The v2 binary face-mode field remains present with value zero. File
layout and downstream reader compatibility are preserved.

Affected files: myheaders/{ichnos_export,dsimstructs,flow_options,
flow_option_schema,user_input}.h, tests/ichnos_export_tests.py,
examples/shared_flow/ichnos.ini and Ichnos/input/migration documentation.
Verification: native WSL Debug build passed. The 40-case Ichnos suite
passed on ranks 1-4, including refined interfaces, moving mesh, binary and
ASCII, write retries, eight v2 comparisons and the actual Redist/Ichnos
readers. On the nonuniform well/stream case all eight interior samples
per cell match the original velocity cloud within its six-decimal output
precision, and the test checks transverse variation of the x component.
CTest passed 4/4. MPI output: /tmp/npsat-ichnos-direct-fem.
Remove Ichnos_face_mode from v1 INI files; it is still a v2 option.
Remaining work: MNW coupling and the existing migration milestones.

## 2026-12-19 - Single source integration and v2 Ichnos velocity export

Well and stream geometry, quadrature and distributed applied-rate reductions
are each evaluated once per solve. Both system_rhs (full constraints) and
reaction_rhs (hanging-only constraints) receive the same cell-local load.
The budget obtains the signed MPI-reduced source rates from the source
routines, avoiding subtraction of two accumulated RHS sums. The
update_elevation_from_head flag replaces useSolution2UpdateMesh and is enabled
only after successful free-surface interpolation for an unconfined update.
Connectivity remains fixed throughout solution.

Added the v2 Output.Save_ichnos_data, Ichnos_format, Ichnos_points_per_cell,
Ichnos_face_mode, Velocity_write_batch_size, Ichnos_write_max_attempts and
Ichnos_write_retry_delay_seconds options, plus v1's both representation and
Ichnos_write_graph switch. The final FEM solution supplies physical Darcy
face-average fluxes for local RT0 reconstruction and Gauss sampling. Fine/coarse
selection follows v2's hanging-interface rules. The graph uses sorted owned
CellIds and vertex-sharing local/ghost neighbors. Darcy velocity is exported
in model length/time units as in v2. Porosity and unit conversion belong in
Ichnos. The legacy velocity export is a separate existing option.

Both ASCII and binary files use v2's exact _4redist_ filenames and record
order. Binary has NPSIVL1/NPSIGR1 headers and length-prefixed CellIds.
The binary writer serializes
fixed-width fields individually and checks the little-endian IEEE-754 host
representation. Rank-batched writes use temporary part files, explicit flush
and close, full readback comparison (including EOF), same-directory rename,
collective verification, bounded retries and configurable delay. Error
messages identify the file and failed operation; temporary cleanup only
unlinks files, preserving any directory obstructing a write. The Redist
conversion publishes RDIVEL1/RDIGRP1 files read by Ichnos.

Affected files: myheaders/{steady_state,wells,streams,dsimstructs,flow_options,
flow_option_schema,user_input,npsat,ichnos_export,ichnos_output}.h,
tests/{ichnos_export_tests.py,ichnos_output_tests.cc,ichnos_reader_probe.cc,
CMakeLists.txt}, examples/shared_flow/{ichnos.ini,README.md} and the migration
and input/output documentation. The wire format is compatible with v2 and the
existing Redist and Ichnos readers. Both and graph-off are optional v1
extensions; v2 accepts ascii/binary and always writes the graph. The v2
prototype and downstream repositories were used read-only.

Verification: native WSL Debug build passed. The dedicated Ichnos MPI suite
passed 40 cases on ranks 1-4, including both formats, one and eight samples,
fine and coarse refined interfaces, moving elevations, graph-off ASCII and
binary, single source
integrations, malformed options, permanent failures, transient retries and
safe preservation of a directory obstructing a temporary file.
Actual locally compiled Redist and a probe against the unmodified Ichnos
velocity and graph readers passed for all four source rank counts and both
sample densities. CTest passed 4/4 including deliberate header, payload,
truncation, trailing-byte and graph-ID corruption/rewrite tests. Existing
shared-input (52), boundary (32), initial-mesh (70) checks passed on ranks
1-4. Legacy fixed and moving baselines on ranks 1 and 2 have zero decoded
VTU difference and identical solver diagnostics. Logs are under
/tmp/npsat-ichnos-verified, /tmp/npsat-ichnos-{shared,boundary,mesh,ctest,
legacy1,legacy2}. Direct v2 binary comparisons passed on all four source rank counts at
one and eight sample locations: exact header/graph bytes and numeric
velocity records within 1e-8.

Remaining work: MNW coupling (3), robust elevation convergence (4), solver
improvements (5), full per-entity budgets and general flow/checkpoint
exports (6), and heterogeneous cross-code/Aqua GCC 5 verification (7).
Continuous FEM tracking velocity reconstruction does not provide HMFEM's
cellwise conservation and should be assessed on heterogeneous models.

## 2026-12-18 - Initial refinement, fixed connectivity and mesh inspection

Before MNW, migrated v2's Refinement options and defaults into the v1 INI
schema. Global refinement precedes local union passes for well screens,
streams, top/depth and Dirichlet/GHB/Neumann faces. Top-depth marking
exchanges membership across MPI ghost cells. Wells use the v2 clipped
overlap threshold min(absolute length, fraction times local cell height).
Stream refinement uses valid perimeter ordering, a conservative spatial
search radius and positive intersection area. BOX and FILE grid creation use the
configured vertical fractions, including nonuniform layers.

All topology changes are confined to preparation. Removed the solution-driven
Kelly error refinement/coarsening path and its INI keys (FEM.MaxRefinements,
FEM.TopFraction, FEM.BottomFraction, FEM.MinElementSize and
FEM.BoundaryRefinement). Legacy PRM accepts zero adaptive cycles only.
Unconfined iterations restore the relative elevations and move z coordinates
from the latest solved top; hanging-node constraints and shared vertex
communication preserve the mesh geometry. Confined runs perform one solve.
The existing elevation algorithm still needs the planned convergence and
mesh-quality improvements in milestone 4.

Split scalar mapping and physical data loading in user_input.h; the schema
remains in flow_option_schema.h and source-file reads have their own stage in
flow_options.h. Moved preparation, classification, local marking and output
into initial_mesh.h. NPSAT uses the already initialized conductivity tensor.
Comments explain the intended geometry, distributed marking, movement and
diagnostic fields. Corrected the existing legacy PRM Neumann key lookup to
its declared Sources & Sinks subsection. Budget formatting now restores the
previous stream precision so later solver diagnostics retain their format. Added Print_mesh_with_prop and Print_mesh_exit; inspection
mode can export MNW geometry before MNW assembly exists. The plain initial mesh
is VTK in serial and VTU/PVTU in MPI. Property VTU/PVTU contains cell-local nodal
K, porosity, Sy/Ss, recharge, boundary conditions and processor identifiers.

Affected files: npsat.cc, myheaders/{dsimstructs,flow_options,
flow_option_schema,user_input,npsat,initial_mesh,make_grid,wells,streams,steady_state}.h,
tests/initial_mesh_tests.py, example INIs/notebook and the input/migration
documentation. Existing analytic fixtures explicitly disable the new defaults
to retain their coarse reference mesh. Old INIs need removal of adaptive FEM
keys. No prototype files were modified. Remaining work: MNW coupling (3),
mesh movement robustness (4), solver/outputs (5-6) and cross-code/Aqua
verification (7).

Verification: native WSL Debug builds succeeded. The expanded
`tests/initial_mesh_tests.py` suite passed 70 cases on ranks 1-4 at
`/tmp/npsat-initial-mesh-release`: default, individual and repeated target
refinement, screen threshold, graded BOX/FILE slices, nonzero property output,
MPI invariance, mesh-only exit and fixed connectivity during movement.
The shared-input suite passed 52 checks and the boundary suite passed 32
cases on ranks 1-4 at `/tmp/npsat-shared-release` and
`/tmp/npsat-boundary-release`. A fresh native test build passed 3/3 CTest
cases in `/tmp/npsat-refinement-ctest`. All 19 notebook code cells compiled
after updating the INI template. Legacy PRM fixed and moving baselines
passed on ranks 1 and 2, with zero maximum decoded VTU difference and
identical solver/source diagnostics after restoring the budget stream precision.
Artifacts: `/tmp/npsat-refinement-legacy1-final` and
`/tmp/npsat-refinement-legacy2-final`. Aqua GCC 5 verification remains open.

## 2026-12-17 - Configurable 3D steady-state notebook

Added `examples/steady_state_3d_example.ipynb`, adapted from the supplied v2
`Box_case01` notebook, and a narrow `.gitignore` exception for that file to
demonstrate preparation of a spatially heterogeneous
3D v1 FEM flow case. The notebook uses the attached `gw_python` helpers,
principally `npsat_2_utilities.py`, for mesh, gridded/scattered/constant
interpolants and vertically layered Dirichlet files; it also uses the legacy
module's Plotly triangulation helper. Small sections prepare a FILE-based
quadrilateral mesh, gridded top, scattered bottom, four conductivity layers,
constant porosity, three recharge interpolation styles, shared-format wells and
streams, lateral heads, a 3D surface preview and the final INI configuration.

The example targets the implemented steady contract: `Steady_state=1`, one
selected stress column, inline FILE-mesh vertical fractions, confined
`MeshIterations=1`, and explicit `WellModel=legacy`. Model name, directory,
domain, resolution, vertical fractions, source counts, seeds and main solver
choices are centralized. `WRITE_INPUTS=False` is the committed default, so
running the notebook does not create inputs until the user deliberately enables
writing. No runtime input grammar or solver behavior changed, and no migration
milestone changed; `Doc/fem_flow_migration.md` is therefore unchanged.

Verified the notebook as valid nbformat-4 JSON and compiled all 19 code cells.
Executed all 19 cells headlessly with the supplied `Box_case01` virtual
environment and `WRITE_INPUTS=False`; plots and all arrays/configuration were
constructed successfully and no model inputs were generated. The WSL system
Python could not perform the runtime check because NumPy is not installed there.
Input generation, `npsat --validate-only`, MPI solving and numerical result
checks remain for the user after choosing parameters and enabling writes.

## 2026-12-16 - Milestone 2 boundary assembly and reaction budgets

Implemented the five boundary-work items in the milestone-2 plan. The INI path
now carries `BC.GHB` and `BC.Neumann` into the solver without the legacy
ParameterHandler adapter overwriting them. Dirichlet, GHB and Neumann use the
same v2-style part records and interpolation masters. Neumann accepts only
`BOT`, `EDGE` and `EDGETOP`; top flux is recharge and `TOP` is an error.
The obsolete multiplier/BOUNDARY_LINE Neumann grammar was removed from this
branch. Lateral regions use buffered polylines with directional overlap, avoiding
endpoint matches on perpendicular domain sides. Configured GHB parts matching no
face and cross-type overlaps fail explicitly.

`steady_state.h` now assembles inward prescribed Neumann flux and Robin GHB
terms on physical faces, preserves geometric-top recharge independently of
custom IDs, rejects unanchored pure-Neumann systems, and retains an
unconstrained/hanging-node-condensed operator for reactions. Each solve reports
signed Recharge, Neumann, GHB, Dirichlet, Wells and Streams totals plus absolute
and normalized imbalance. GHB conductance must be finite and nonnegative.

Added `examples/boundary_flow/` and `tests/boundary_flow_tests.py`. The suite
checks both GHB flow directions, stress columns 0/1, zero conductance, equal
heads, bottom/lateral prescribed flux, moving-mesh iterations, overlap/top-flux/
negative-conductance/missing-file errors, analytic heads, reactions, closure and
partition invariance on MPI ranks 1-4. Native WSL Debug build passed and the
suite passed 32 cases:
`python3 tests/boundary_flow_tests.py --exe cmake-build-debug-wsl/npsat
--output /tmp/npsat-boundary-flow-final8 --ranks 1-4`.


The existing shared-input suite also passed 52 checks on ranks 1-4 at
`/tmp/npsat-shared-after-boundaries`. A fresh `tests/` build in
`/tmp/npsat-tests-final` passed 3/3 CTest cases after converting the old
Neumann unit fixture to the shared grammar. The main Debug executable was
rebuilt successfully. Aqua GCC 5/old-MPI verification remains open.

Affected files include the boundary readers/helpers, input adapter, NPSAT driver,
steady FEM assembly, portable tests/examples and flow documentation. Physical
boundary files now follow one shared format; old v1 Neumann boundary files must
be converted and are intentionally not accepted. Existing output files are
unchanged; the new budget line is additional diagnostic output. Remaining work
is milestone 3 MNW coupling, followed by mesh/refinement integration, solver
hardening, complete portable flow outputs and the cross-code/Aqua release gate.


## 2026-12-16 - Portable one-to-four-rank shared-input suite

Extended `tests/shared_flow_tests.py` and `examples/shared_flow/README.md` so the
self-contained many-file input pack runs on configurable MPI ranks 1 through 4
(default `--ranks 1-4`). The suite now checks each positive configuration on
every selected rank count, compares global solution extrema and applied recharge
across partitions, and exercises a representative collective missing-file error
at every rank count. The exhaustive malformed-input matrix runs at the largest
selected count. Durable step-0 decoded comparisons remain for ranks 1 and 2.

Corrected the active WSL checkout path in `AGENTS.md` and
`Doc/fem_flow_migration.md` from `/home/giorgk` to `/home/giorg`. Input
formats, solver behavior and the C++14/GCC 5 compatibility target are unchanged.
Native WSL integration passed 52/52 checks with the existing Debug executable:
`python3 tests/shared_flow_tests.py --exe cmake-build-debug-wsl/npsat --output
/tmp/npsat-shared-1-4 --ranks 1-4`. CTest and the pinned v2 reader probe were
not rerun because no C++ or input file changed. Remaining work: milestone 2
GHB/general Neumann assembly and reaction-based budgets, plus the Aqua GCC 5/
old-MPI deployment gate.

## 2026-12-16 — Native WSL verification and boundary plan

Reviewed `fem-flow-migration` at `4f0c743`. Added the next implementation
plan in [section 2.1](fem_flow_migration.md#21-implementation-plan--2026-12-16).
Added the maintenance rule in `AGENTS.md` and included it in `.gitignore`
as an exception. No solver or input behavior changed.

Native Ubuntu WSL Debug builds passed 3/3 CTest cases and 37 integration
checks. The two-rank overflow case rejected the invalid number as expected.
Fixed and moving INI cases on one and two ranks had zero maximum difference
from the step 0 decoded arrays. The shared reader used the saved v2 reference.
Local artifacts are in `build-wsl-tests/Testing/Temporary/LastTest.log`,
`build-wsl-flow/shared/results.json` and `build-wsl-flow/legacy{1,2}/summary.json`.
Generated files stay local. Reproduction commands are in section 1.1.

Next implement GHB and Neumann face handling and reaction-based budgets.
Aqua GCC 5 and old MPI verification remains open.

## 2026-12-14 — WSL build settings

Commit `4f0c743` updated both CMake files for WSL. Earlier commit `5990885`
contains the Boost input path, shared readers and portable fixtures.
See the [verification example](../examples/shared_flow/README.md).
