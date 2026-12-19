# Boundary-flow examples

These self-contained cases exercise the boundary format shared with the prototype and the FEM solver. Run all analytic cases on one through four MPI ranks with:

```bash
python3 tests/boundary_flow_tests.py --exe cmake-build-debug-wsl/npsat \
  --output /tmp/npsat-boundary-flow --ranks 1-4
```

A boundary file begins with the number of parts. Dirichlet and Neumann records use
`TYPE vertex_count value_master`; GHB records use
`TYPE vertex_count head_master conductance_master`, followed by XY vertices.
`BOT`, `EDGE`, and `EDGETOP` are accepted for Neumann. Top flux is recharge
(`Sources.Rch_Data`), so `TOP` Neumann is rejected. Positive flux is into the
aquifer; GHB conductance is nonnegative and has units of conductivity per length.

The valid cases are top GHB cases selecting stress columns 0 and 1, a bottom Neumann flux,
and a lateral Neumann flux. Their exact linear head profiles and integrated
budgets are checked by the test. The invalid cases cover top Neumann, overlapping
boundary types, negative conductance, and a missing input file. Outputs belong in
`output/` and are intentionally ignored.

## Inspect the refined mesh

The analytic fixtures explicitly disable refinement to keep their original
coarse reference solutions. To inspect the mesh before solving, set the
following values in a copy of an INI file.

```ini
[Refinement]
Initial = 1
Wells = 1
Streams = 1
Top = 1
TopDepth = 1
Dirichlet = 1
GHB = 1
Neumann = 1
WellMinScreenLength = 0.5
WellMinScreenCellFraction = 0.1

[Output]
Prefix = inspect
Print_initial_mesh = 1
Print_mesh_with_prop = 1
Print_mesh_exit = 1
```

Open the mesh-properties PVTU in ParaView. It includes conductivity,
porosity, storage metadata, recharge and boundary-condition indicators.
The output directory must already exist. On 1-4 MPI ranks, the test driver
creates isolated cases and verifies cell counts and mesh properties.

```bash
python3 tests/initial_mesh_tests.py --exe cmake-build-debug-wsl/npsat \
  --output /tmp/npsat-initial-mesh --ranks 1-4
```
