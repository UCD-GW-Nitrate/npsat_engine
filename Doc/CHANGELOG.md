# NPSAT development log

Add the newest change first. Include the date, reason, affected files,
compatibility, verification results and remaining work.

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
