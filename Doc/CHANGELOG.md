# NPSAT development log

Add the newest change first. Include the date, reason, affected files,
compatibility, verification results and remaining work.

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
