# Changelog

## [Unreleased]

### Fixed

- `AveragingRingBuffer`: `mean` no longer keeps the rounding error of large values, or NaN and infinity, after they have left the buffer.
- `AveragingRingBuffer`: `mean` of `float16` vectors no longer overflows while summing.
- EMA calculators copy the initial array, so `update` no longer writes to the caller's array.
- `EMACalculator.value` no longer changes after it was read when the calculator is updated.

## [0.1.0] - 2026-12-27

### Added

- `RowGroups`: how the rows of packed arrays are divided into consecutive groups (compressed sparse rows), such as the detections of each image of a batch. It validates the offsets once and gives counts, the group of each row, the slice of a group, selection of rows or groups, concatenation, and construction from counts or sorted group indices.
- `ReadOnlyArray`: read-only views for the arrays of immutable value types.
