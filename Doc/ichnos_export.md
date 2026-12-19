# Redist / Ichnos velocity export (steady FEM flow)

The export is opt-in. It runs once after the final solve, on the geometry
that corresponds to that solution. The following INI section uses the
same option names and defaults as the v2 exporter, plus the optional both
format and graph switch.

```ini
[Output]
Prefix = box_steady_3d
Save_ichnos_data = 1
Ichnos_format = binary
Ichnos_points_per_cell = 1
Ichnos_write_graph = 1
Velocity_write_batch_size = 16
Ichnos_write_max_attempts = 3
Ichnos_write_retry_delay_seconds = 10
```

| Key | Default | Meaning |
| --- | --- | --- |
| Save_ichnos_data | 0 | Enable the final steady tracking export |
| Ichnos_format | ascii | ascii, binary or both. Mode names are case insensitive |
| Ichnos_points_per_cell | 1 | One center Gauss point or eight order-two Gauss points |
| Ichnos_write_graph | 1 | Write the cell graph. This is a v1 extension; v2 always writes the graph |
| Velocity_write_batch_size | 16 | Maximum rank writers operating concurrently |
| Ichnos_write_max_attempts | 3 | Maximum complete write/readback attempts per batch |
| Ichnos_write_retry_delay_seconds | 10 | Wait between failed attempts. Zero retries immediately |

## Physical velocity and graph

The solved Q1 nodal heads determine the physical head gradient at each
cell's quadrature points. The FEM exporter evaluates Darcy velocity directly
as q = -K grad(h), using conductivity at the same points and the final mesh
geometry. This is the method of the original v1 velocity-cloud exporter.
Gradients can differ across cell interfaces. Each cell supplies its own
samples, including at refinement interfaces.

Ichnos_points_per_cell is the actual sample count in 3D, as in v2:
1 is Gauss order 1 (the reference-cell center), and 8 is Gauss order 2
(two points per coordinate, for eight interior points). The order-two
reference locations are all combinations of (1 +/- 1/sqrt(3))/2.
The FEM Ichnos exporter samples every cell with the chosen rule.
Remove Ichnos_face_mode from v1 INI files; this option is specific to
the v2 face-flux reconstruction.

Values are Darcy
velocities in model length/time units, with no legacy velocity multiplier
and no porosity division. Supply porosity and any time/unit multiplier in
Ichnos. The diameter is the maximum XY bounding-box dimension and the ratio
is diameter divided by bounding-box height, as in v2.

Owned cells are sorted by string CellId. Graph records list the unique
sorted IDs of other cells sharing a vertex. Relevant MPI ghosts supply the
cross-rank neighbors. A graph-disabled export still records the CellIds in
velocity records, and retains the correct owned cell count in its header.

## Exact v2 file contract

For prefix `model`, rank zero produces `model_4redist_0000.vel.bin`
and `model_4redist_0000.grph.bin`. ASCII uses `.vel` and `.grph` with
the same base name. In both mode both file pairs are created. The ASCII
coordinates, velocities, diameter and ratio have 16 digits after the decimal
in scientific notation. Each velocity line contains

```text
x y z vx vy vz source_rank diameter ratio CellId
```

Each graph line contains center XYZ, neighbor count, CellId, and neighbor
CellIds. Binary uses the v2 version-1 protocol on little-endian IEEE-754 hosts.
There are no native struct-padding bytes.

- Velocity header: eight bytes `NPSIVL1\0`, six uint32 values (version=1,
  dimension=3, rank, processor count, points per cell, reserved v2 face-mode
  field fixed to 0 for FEM), then uint64 owned-cell count and uint64 velocity-point count.
- Velocity records: six float64 values (XYZ and Darcy vector), uint32 source
  rank, two float64 values (diameter and ratio), then CellId.
- Graph header: eight bytes `NPSIGR1\0`, four uint32 values (version=1,
  dimension=3, rank, processor count), then uint64 owned-cell count.
- Graph records: three float64 center coordinates, uint32 neighbor count,
  CellId, and each neighbor CellId.
- Every CellId is a uint32 byte length followed by exactly those string
  bytes, without a null terminator.

The v2 `_4redist_` input files are read by **Redist**. Redist converts them
to the redistributed `RDIVEL1` and `RDIGRP1` binary files that Ichnos
consumes. For binary graph mode, keep six logical source columns
(vx, vy, vz, rank, diameter, ratio) and use all six output columns. Example
Redist configuration for a four-rank NPSAT run redistributed to an
independently specified set of target polygons:

```text
4 /path/to/output/model_4redist_ 4 .vel.bin 1 1 binary binary 16 3 10
6 6 1 2 3 4 5 6
16 16 16 0 16 16
/path/to/actual_dom.dat /path/to/expanded_dom.dat
/path/to/output/model_ichnos_
```

The graph flag 1 and overlap count 1 are an example, adjusted to the target
domains. The velocity output suffix is inherited as .vel.bin. Ichnos CLOUD
input can use this redistributed binary velocity file and its matching
.grph.bin graph. Use a fresh output directory or prefix when changing rank
counts or disabling graph output because files from previous runs may remain.

## Write safety

Each rank writes temporary .part files, explicitly flushes and closes them,
then reloads and compares every binary field and trailing EOF with the
original records. ASCII is also verified line by line. Only verified local
files are renamed to the exact v2 filenames in the same directory. The MPI
rank batches use a collective failure reduction and bounded retry delay,
so all ranks advance together and a permanent write failure ends the run.
A failed run may have completed files from earlier rank batches; rely on
successful program completion as the validity signal for the whole dataset.
The v2 file format and names do not include a separate manifest.

## Reproduce the tests

From the repository root in WSL:

```bash
python3 tests/ichnos_export_tests.py --exe cmake-build-debug-wsl/npsat \
  --output /tmp/npsat-ichnos-example --ranks 1-4
```

The test decodes the wire format independently, compares both representations,
checks the analytic Darcy vector and graph, tests refined/moving meshes,
checks source assembly, compares nonuniform gradients with the original v1
velocity cloud, and forces permanent and transient write failures.
CTest's ichnos_binary_readback corrupts contents and verifies that the same
writer rejects and rewrites them.

For the real downstream compatibility test, build the local Redist source
and the optional probe against the real, unmodified Ichnos headers:

```bash
mpicxx -std=c++14 -O0 /mnt/g/UCDAVIS/redist/redist.cpp \
  -o /tmp/npsat-redist-reader -lboost_mpi -lboost_serialization \
  -lboost_timer -lboost_chrono -lboost_filesystem -lboost_system
mpicxx -std=c++14 -O0 -D_USEHF=0 \
  -I/mnt/g/UCDAVIS/ichnos/ichnos_code tests/ichnos_reader_probe.cc \
  -o /tmp/npsat-ichnos-probe -lboost_mpi -lboost_serialization \
  -lboost_program_options -lgmp -lmpfr
python3 tests/ichnos_export_tests.py --exe cmake-build-debug-wsl/npsat \
  --output /tmp/npsat-ichnos-readers --ranks 1-4 \
  --redist /tmp/npsat-redist-reader --ichnos-probe /tmp/npsat-ichnos-probe
```

The probe calls Ichnos's actual redistributed velocity and graph readers.
A particle release configuration is unnecessary for this reader test.
Add the optional hook for a direct match with the v2 executable:

```bash
  --v2 /home/giorg/projects/npsat_v2_9_3/cmake-build-debug-wsl/npsat_v2
```

On the analytic box, the v1/v2 velocity headers and graph files match
byte-for-byte, and decoded velocity samples agree within 1e-8 for source
ranks 1-4 and both sampling densities. The real Redist and Ichnos readers
accept the resulting redistributed files.
