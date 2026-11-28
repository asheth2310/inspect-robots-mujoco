# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- CI on Linux and macOS (Python 3.11 and 3.12): lint, strict types, the
  conformance tests with a 100% coverage gate, the 200-layout baseline and an
  end-to-end `inspect-robots run`.
- Project URLs (homepage, source, issues, CI) in the package metadata.

## [0.1.0] - 2026-11-27

### Added
- `mujoco_push` embodiment: a position-controlled spherical pusher and a free
  cube on a table, with `front` and `top` cameras and `eef_delta_pos` actions.
- `mujoco_push_scripted` baseline policy.
- `mujoco-push` task with seeded layouts, scored by `success_at_end`.
