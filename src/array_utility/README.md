# array_utility

## Overview

`array_utility` provides utilities for packed and streaming NumPy arrays.

## Components

| Component | Description |
| --------- | ----------- |
| [ema](ema/README.md) | EMA calculators for numeric and bit-encoded arrays |
| [ring_buffer](ring_buffer/README.md) | Fixed-length ring buffers for numeric and bit-encoded arrays |
| [row_groups.py](row_groups.py) | `RowGroups`: the division of packed arrays into consecutive groups of rows, by validated offsets |
| [read_only_view.py](read_only_view.py) | `create_read_only_view`: read-only views for the arrays of immutable value types |
| [py.typed](py.typed) | PEP 561 marker for type checkers |
