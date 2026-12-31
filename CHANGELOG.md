# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- README now reflects the 11 C4 experiment modules and table renderer, describes the
  answer-relevance pilot modules, distinguishes generated output from committed report
  paths, and documents Windows virtual environment activation (#7).

### Added
- Tests that the committed paper tables and README numbers match the JSON artefacts (#5).

### Changed
- Paper: restructured the conclusion and limitations for readability.

### Fixed
- Tests run without `pip install` (`conftest.py` added), and the README install
  line is corrected.

## [1.0-vecdb2026] - 2026-06-16

### Added
- Initial artefact release for the VecDB@VLDB 2026 submission: compiled PDF, 8 JSON
  result artefacts, 7 auto-rendered LaTeX tables, a minimal runnable Python slice
  (detector, LLM-as-judge, dense retrieval, FEVER loader) and 9 experiment scripts.

[Unreleased]: https://github.com/sarkar-dipankar/ebrag-vecdb-2026-paper/compare/v1.0-vecdb2026...HEAD
[1.0-vecdb2026]: https://github.com/sarkar-dipankar/ebrag-vecdb-2026-paper/releases/tag/v1.0-vecdb2026
