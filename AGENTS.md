# NPSAT development

Work in Ubuntu WSL at `/home/giorgk/projects/npsat_engine` using native
CMake and MPI without Docker. Prefer C++11 features compatible with GCC 5.
The deal.II build uses C++14.

Read `Doc/CHANGELOG.md` and `Doc/fem_flow_migration.md` before editing.
For every code, build, test or input format change, update `Doc/CHANGELOG.md`
in the same change. Add a dated entry describing behavior, reason, affected
files, compatibility, tests actually run and remaining work. Update the
migration record when a milestone changes. Keep generated outputs out of Git.
