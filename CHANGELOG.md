# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- Steps that declare the fields they read and write (`@annchain.step`), the AnnData and DataFrame kinds, output stores
  and views, the planner and in-memory chains (`annchain.Plan`), the `annchain` command, and the built-in steps
  `add_split_labels`, `add_mask`, `add_normalized`, `add_pca`, `add_zscore`, `add_whitening`, `select`, `materialize`
