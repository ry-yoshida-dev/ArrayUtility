# ArrayUtility

## Overview

`ArrayUtility` provides typed, NumPy-based utilities for packed and streaming arrays: the grouping of rows in packed arrays (`RowGroups`, e.g. the detections of each image of a batch), read-only views for immutable value types (`create_read_only_view`), and exponential moving average (EMA) and fixed-size ring buffers, including bit-oriented variants for `uint8` data.

## Installation

Requires Python 3.12+.

Own dependencies such as `array-type` come from the ry-yoshida-dev package index:

```bash
uv pip install . --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

```python
import numpy as np
from array_utility import AveragingRingBuffer, EMACalculator, RowGroups

# Rows of three images packed into one array
scores = np.array([0.9, 0.2, 0.8, 0.7])
groups = RowGroups.from_counts(np.array([2, 0, 2]))
print(scores[groups.rows_of(2)])  # [0.8, 0.7]
rows, confident_groups = groups.select(scores > 0.5)
print(scores[rows], confident_groups.counts)  # [0.9, 0.8, 0.7] [1, 0, 2]

# EMA
ema = EMACalculator(alpha=0.2, value=np.array([0.0, 0.0], dtype=np.float32))
ema.update(np.array([1.0, 3.0], dtype=np.float32))
print(ema.value)

# Ring buffer + running mean
buf = AveragingRingBuffer.build(n=3, init_value=np.array([0.0, 0.0], dtype=np.float32))
buf.update(np.array([1.0, 2.0], dtype=np.float32))
buf.update(np.array([2.0, 4.0], dtype=np.float32))
print(buf.latest)  # [2.0, 4.0]
print(buf.mean)  # mean over fixed window size (n=3)
```
