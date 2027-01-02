# Changelog

All notable changes to `scitex-repro` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] — 2027-01-02

### Added

- Run `examples/galaxy.py` to draw three galaxies and compare the results in
  your browser. Running seed 42 twice gives the same drawing. Seed 7 gives a
  different one.

### Fixed

- If TensorFlow fails to load, the random-state manager warns you and keeps
  working with the other libraries.
- On Python 3.13, the development extra uses NumPy below 2.6 so the TensorFlow
  seeding test can run.
- Removed a stray dependency list from the linter settings. The dependencies
  are listed in the `dev` extra.

## [0.2.0] — 2026-12-25

- ci: the release jobs expand a leading `~` in the configured paths, use
  `/usr/bin/apptainer` where the configured shim is missing, and accept the two
  Apptainer builds of our runners (1.5.3 and 1.5.5), each by its digest. The
  release of 0.1.8 stopped on the first of these; 0.1.8 was never published.

- Add `hash_array(arr, version=2)`, which covers dtype, shape and content (#47).
  - What was wrong: since the first release (0.1.3), and before that in
    `scitex.repro`, `hash_array()` hashes the raw bytes only. Arrays with the
    same bytes but another shape or dtype get the same value, for example
    `(2, 3)` and `(3, 2)`, or `np.zeros(4, int)` and `np.zeros(4)`. For object
    arrays it hashes memory addresses, so equal content can give different
    values; padding bytes of aligned structured arrays and of long doubles can
    do the same.
  - Stored values stay valid: `hash_array(arr)` returns what it always did. New
    values start with `v2-`, so a record says which version it needs:
    `hash_array(arr, version=2 if stored.startswith("v2-") else 1) == stored`.
  - Who should look again: anyone who took a matching value as proof that shape
    or dtype did not change, or who stored values of object arrays, aligned
    structured arrays or long doubles. Compare shape and dtype once by hand and
    store a version 2 value.
  - The default version now gives a `UserWarning` for object arrays. Version 2
    refuses content it cannot hash (`TypeError`), and masked arrays.

- Fix Python random state after cold optional-framework imports so first and later
  manager constructions start at the same seed; add a fresh-process regression.

- fix: resolve RNG state under `repro/runtime/rng` per local-state-directives convention (PR #15)

## [0.1.8] — 2026-10-02

- Replace removed `scitex.logging` calls with the standalone `scitex-logging`
  package and keep verbose diagnostics behind the existing `verbose` flag.
- Require the Logger 0.2.2 and Dev 0.62.2 baselines used by the current genuine
  Python 3.11, 3.12 and 3.13 checks; later releases remain eligible.
- Deliver freshly built documentation as a bounded artifact for content review
  and an ordinary protected PR instead of a rejected direct push to develop.
- Isolate release jobs, verify the CI executable/image, require full extras and
  check source, wheel, sdist and installed runtime files before OIDC publication.

## [0.1.6] — 2026-05-17

- Bump release version for workflow alignment.
- fix(workflows): resync integrated release pipeline from scitex-dev v0.11.20 (#10)
- fix(workflows): resync canonical pypi/rtd-sphinx from scitex-dev (#9)
- fix(workflows): standardize to scitex-dev canonical set (#8)

## [0.1.5] — 2026-04-24

- Bump release version for CI v0.11.20 alignment.
- fix(tests): clear PA-306 + PA-307 test-quality violations (#5)
- ci: normalize workflow filenames + README badges per PS-164
- quality: subprocess-coverage wiring + codecov.yml + workflow merge + audit whitelist
- docs(readme): recommend uv pip install `<pkg>`[all] (faster resolver)
- fix(repro): widen tensorflow / torch import probes past ImportError

## [0.1.4] — 2026-04-23

- audit: clear PS204x2 + PS107/110/112/113 (canonical README + test layout)
- chore(structure): audit-project compliance — tests mirror layout
- fix(release-safety): opt-in publish-pypi.yml (workflow_dispatch only)
- fix(skills): add canonical frontmatter (name, description, tags)
- fix(api): PA501/PA201/PA203 hygiene — `from __future__ import annotations`, `__version__` in `__all__`, fallback `0.0.0+local`

## [0.1.3] — 2026-04-19

- Initial standalone release from monolithic `scitex.repro` module.
- Initial CHANGELOG entry — see git log for prior history.
