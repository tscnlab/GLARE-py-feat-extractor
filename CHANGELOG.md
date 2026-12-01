# Changelog

## 1.0.1 — 2026-12-01

- Add the MIT licence and `CITATION.cff`; align package, Python and lockfile
  versions with the `v1.0.1` tag. No extraction, model or dependency change;
  the cohort exports produced with v1.0.0 remain valid.

## 0.4.1 — 2026-10-22

- Align Python, package and lockfile versions with the corrected `v0.4.1`
  cohort-run snapshot. The existing `v0.4.0` tag points to code reporting
  version 0.3.0 and cannot satisfy the matching-tag release guard.
- Preserve the previous tag and the strict release check. This is a metadata
  correction to the prepared production workflow, not an extraction/model or
  dependency change. Existing source-bound containers do not need rebuilding.
- Test version consistency so future releases cannot silently leave package
  metadata or the lockfile behind the Python version.
