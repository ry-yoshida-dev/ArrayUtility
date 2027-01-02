# Changelog

## [0.3.0] - 2027-01-01

### Changed

- **Breaking:** `ReadOnlyArray.of` is the function `create_read_only_view`. It always creates a view, also of arrays that are already read-only.

## [0.2.0] - 2026-12-28

### Fixed

- `AveragingRingBuffer`: `mean` no longer keeps the rounding error of large values, or NaN and infinity, after they have left the buffer.
- `AveragingRingBuffer`: `mean` of `float16` vectors no longer overflows while summing.
- EMA calculators copy the initial array, so `update` no longer writes to the caller's array.
- `EMACalculator.value`, `latest` and `get_last_k` no longer change after they were read when the calculator or buffer is updated.
- Ring buffers: `extend` with the buffer's own `value` no longer stores wrong rows when it wraps around.

### Changed

- Ring buffers raise `TypeError` for vectors whose dtype cannot be stored without changing kind, such as floats in an integer buffer. `RingBuffer` truncated them silently.

## [0.1.0] - 2026-12-27

### Added

- `RowGroups`: how the rows of packed arrays are divided into consecutive groups (compressed sparse rows), such as the detections of each image of a batch. It validates the offsets once and gives counts, the group of each row, the slice of a group, selection of rows or groups, concatenation, and construction from counts or sorted group indices.
- `ReadOnlyArray`: read-only views for the arrays of immutable value types.
