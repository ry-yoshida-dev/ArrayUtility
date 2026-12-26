# Changelog

## [0.1.0] - Unreleased

### Added

- `RowGroups`: how the rows of packed arrays are divided into consecutive groups (compressed sparse rows), such as the detections of each image of a batch. It validates the offsets once and gives counts, the group of each row, the slice of a group, selection of rows or groups, concatenation, and construction from counts or sorted group indices.
- `ReadOnlyArray`: read-only views for the arrays of immutable value types.
