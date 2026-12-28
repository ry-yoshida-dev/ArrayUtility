# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from array_utility import (
    AveragingRingBuffer,
    BitAveragingRingBuffer,
    BitEMACalculator,
    BitRingBuffer,
    EMACalculator,
)
from array_utility.ring_buffer.standard import RingBuffer


class TestEMACalculator(unittest.TestCase):
    def test_update(self) -> None:
        ema = EMACalculator(alpha=0.2, value=np.array([0.0, 10.0], dtype=np.float32))
        ema.update(np.array([10.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(ema.value, np.array([2.0, 8.0], dtype=np.float32))

    def test_requires_floating_dtype_and_matching_shape(self) -> None:
        with self.assertRaises(TypeError):
            _ = EMACalculator(alpha=0.2, value=np.array([0, 10], dtype=np.int32))  # pyright: ignore[reportArgumentType]

        ema = EMACalculator(alpha=0.2, value=np.array([0.0, 10.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            ema.update(np.array([[10.0, 0.0]], dtype=np.float32))

    def test_update_leaves_the_initial_array_unchanged(self) -> None:
        initial = np.array([0.0, 10.0], dtype=np.float32)
        ema = EMACalculator(alpha=0.2, value=initial)
        ema.update(np.array([10.0, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(initial, np.array([0.0, 10.0], dtype=np.float32))

    def test_value_read_earlier_does_not_change(self) -> None:
        ema = EMACalculator(alpha=0.5, value=np.array([0.0], dtype=np.float32))
        before = ema.value
        ema.update(np.array([10.0], dtype=np.float64))
        np.testing.assert_array_equal(before, np.array([0.0]))
        np.testing.assert_array_equal(ema.value, np.array([5.0]))
        self.assertEqual(ema.value.dtype, np.float32)


class TestBitEMACalculator(unittest.TestCase):
    def test_value_thresholds_bits_with_ema(self) -> None:
        ema = BitEMACalculator.build(
            alpha=0.4, value=np.array([0b00000000], dtype=np.uint8)
        )
        ema.update(np.array([0b11110000], dtype=np.uint8))
        np.testing.assert_array_equal(ema.value, np.array([0b00000000], dtype=np.uint8))

        ema.update(np.array([0b11110000], dtype=np.uint8))
        np.testing.assert_array_equal(ema.value, np.array([0b11110000], dtype=np.uint8))

    def test_requires_uint8_input(self) -> None:
        with self.assertRaises(TypeError):
            _ = BitEMACalculator.build(
                alpha=0.2,
                value=np.array([1.0], dtype=np.float32),  # pyright: ignore[reportArgumentType]
            )

        ema = BitEMACalculator.build(
            alpha=0.2, value=np.array([0b00000000], dtype=np.uint8)
        )
        with self.assertRaises(TypeError):
            ema.update(np.array([1.0], dtype=np.float32))  # pyright: ignore[reportArgumentType]

    def test_requires_matching_shape(self) -> None:
        ema = BitEMACalculator.build(
            alpha=0.2, value=np.array([0b00000000], dtype=np.uint8)
        )
        with self.assertRaises(ValueError):
            ema.update(np.array([0b11110000, 0b00001111], dtype=np.uint8))


class TestRingBuffer(unittest.TestCase):
    def test_build_requires_positive_n(self) -> None:
        with self.assertRaises(ValueError):
            _ = RingBuffer.build(n=0, init_value=np.array([0.0, 0.0], dtype=np.float32))

    def test_update_extend_and_accessors(self) -> None:
        buf = RingBuffer.build(n=3, init_value=np.array([0.0, 0.0], dtype=np.float32))
        buf.update(np.array([1.0, 1.0], dtype=np.float32))
        buf.extend(np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32))

        np.testing.assert_array_equal(
            buf.latest, np.array([3.0, 3.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            buf.get_last_k(2),
            np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            buf.ordered_value,
            np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        )

    def test_extend_warns_and_truncates_when_input_exceeds_capacity(self) -> None:
        buf = RingBuffer.build(n=3, init_value=np.array([0.0], dtype=np.float32))
        values = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            buf.extend(values)
        self.assertEqual(len(caught), 1)
        self.assertIn("truncating", str(caught[0].message))
        np.testing.assert_array_equal(
            buf.ordered_value,
            np.array([[2.0], [3.0], [4.0]], dtype=np.float32),
        )

    def test_requires_matching_shape_for_update_and_extend(self) -> None:
        buf = RingBuffer.build(n=3, init_value=np.array([0.0, 0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            buf.update(np.array([[1.0, 1.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            buf.extend(np.array([[1.0], [2.0]], dtype=np.float32))

    def test_get_last_k_rejects_negative_k(self) -> None:
        buf = RingBuffer.build(n=3, init_value=np.array([0.0, 0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            _ = buf.get_last_k(-1)

    def test_writes_into_the_given_storage_but_returns_copies(self) -> None:
        for buffer_type in (RingBuffer, AveragingRingBuffer):
            with self.subTest(buffer_type=buffer_type.__name__):
                initial = np.zeros((3, 1), dtype=np.float32)
                buf = buffer_type(n=3, value=initial)
                buf.update(np.array([1.0], dtype=np.float32))
                np.testing.assert_array_equal(initial, np.array([[1.0], [0.0], [0.0]]))

                latest = buf.latest
                last = buf.get_last_k(1)
                buf.extend(np.full((3, 1), 9.0, dtype=np.float32))
                np.testing.assert_array_equal(latest, np.array([1.0]))
                np.testing.assert_array_equal(last, np.array([[1.0]]))

    def test_extend_with_own_value(self) -> None:
        for buffer_type in (RingBuffer, AveragingRingBuffer):
            with self.subTest(buffer_type=buffer_type.__name__):
                buf = buffer_type(n=3, value=np.array([[1.0], [2.0], [3.0]]))
                buf.update(np.array([4.0]))
                buf.extend(buf.value)
                np.testing.assert_array_equal(
                    buf.ordered_value, np.array([[4.0], [2.0], [3.0]])
                )
                np.testing.assert_array_equal(buf.mean, np.array([3.0]))

    def test_rejects_floats_in_an_integer_buffer(self) -> None:
        for buffer_type in (RingBuffer, AveragingRingBuffer):
            with self.subTest(buffer_type=buffer_type.__name__):
                buf = buffer_type.build(n=2, init_value=np.array([0], dtype=np.int64))
                with self.assertRaises(TypeError):
                    buf.update(np.array([1.5]))
                with self.assertRaises(TypeError):
                    buf.extend(np.array([[1.5]]))


class TestAveragingRingBuffer(unittest.TestCase):
    def test_mean_uses_cached_accumulator_after_updates(self) -> None:
        buf = AveragingRingBuffer.build(
            n=3, init_value=np.array([0.0, 0.0], dtype=np.float32)
        )
        buf.update(np.array([1.0, 2.0], dtype=np.float32))
        buf.update(np.array([2.0, 4.0], dtype=np.float32))
        buf.update(np.array([3.0, 6.0], dtype=np.float32))
        np.testing.assert_allclose(buf.mean, np.array([2.0, 4.0], dtype=np.float32))

        buf.extend(np.array([[4.0, 8.0], [5.0, 10.0]], dtype=np.float32))
        np.testing.assert_allclose(buf.mean, np.array([4.0, 8.0], dtype=np.float32))

    def test_requires_matching_shape_for_update_and_extend(self) -> None:
        buf = AveragingRingBuffer.build(
            n=3, init_value=np.array([0.0, 0.0], dtype=np.float32)
        )
        with self.assertRaises(ValueError):
            buf.update(np.array([[1.0, 2.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            buf.extend(np.array([[1.0], [2.0]], dtype=np.float32))

    def test_mean_recovers_after_large_and_non_finite_values_leave(self) -> None:
        for outlier in (1e8, np.nan, np.inf):
            for offset in range(3):
                for is_batch in (False, True):
                    with self.subTest(
                        outlier=outlier, offset=offset, is_batch=is_batch
                    ):
                        buf = AveragingRingBuffer.build(
                            n=3, init_value=np.array([0.0], dtype=np.float32)
                        )
                        for _ in range(offset):
                            buf.update(np.array([0.0], dtype=np.float32))
                        buf.update(np.array([outlier], dtype=np.float32))
                        values = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
                        if is_batch:
                            buf.extend(values)
                        else:
                            for row in range(len(values)):
                                buf.update(values[row, ...])
                        np.testing.assert_array_equal(
                            buf.mean, np.array([2.0], dtype=np.float32)
                        )

    def test_mean_matches_ring_buffer_for_mixed_writes(self) -> None:
        rng = np.random.default_rng(0)
        for n in (1, 2, 5):
            averaging = AveragingRingBuffer.build(n=n, init_value=np.ones((2, 3)))
            standard = RingBuffer.build(n=n, init_value=np.ones((2, 3)))
            for _ in range(100):
                values = rng.normal(size=(int(rng.integers(0, n + 1)), 2, 3))
                averaging.extend(values)
                standard.extend(values)
                np.testing.assert_allclose(averaging.mean, standard.mean, atol=1e-12)

                value = rng.normal(size=(2, 3))
                averaging.update(value)
                standard.update(value)
                np.testing.assert_allclose(averaging.mean, standard.mean, atol=1e-12)

    def test_float16_mean_does_not_overflow(self) -> None:
        buf = AveragingRingBuffer.build(
            n=4, init_value=np.array([30000.0], dtype=np.float16)
        )
        for _ in range(5):
            np.testing.assert_array_equal(
                buf.mean, np.array([30000.0], dtype=np.float16)
            )
            self.assertEqual(buf.mean.dtype, np.float16)
            buf.extend(np.full((3, 1), 30000.0, dtype=np.float16))


class TestBitRingBuffers(unittest.TestCase):
    def test_bit_ring_buffer_mean_majority(self) -> None:
        # Majority for each bit across the 3 rows should be:
        # [1, 1, 0, 0, 1, 0, 1, 0] == 0b11001010
        value = np.array([[0b11001010], [0b11110000], [0b10001011]], dtype=np.uint8)
        buf = BitRingBuffer(n=3, value=value.copy())
        np.testing.assert_array_equal(buf.mean, np.array([0b11001010], dtype=np.uint8))

    def test_bit_averaging_ring_buffer_mean_and_updates(self) -> None:
        init = np.array([0b00000000], dtype=np.uint8)
        buf = BitAveragingRingBuffer.build(n=3, init_value=init)
        buf.extend(np.array([[0b11110000], [0b11110000], [0b00001111]], dtype=np.uint8))
        np.testing.assert_array_equal(buf.mean, np.array([0b11110000], dtype=np.uint8))

        buf.update(np.array([0b00001111], dtype=np.uint8))
        np.testing.assert_array_equal(buf.mean, np.array([0b00001111], dtype=np.uint8))

    def test_bit_buffers_require_uint8(self) -> None:
        with self.assertRaises(TypeError):
            _ = BitRingBuffer.build(n=2, init_value=np.array([1.0], dtype=np.float32))
        with self.assertRaises(TypeError):
            _ = BitAveragingRingBuffer.build(
                n=2, init_value=np.array([1.0], dtype=np.float32)
            )

        bit_buf = BitRingBuffer.build(
            n=2, init_value=np.array([0b00000000], dtype=np.uint8)
        )
        with self.assertRaises(TypeError):
            bit_buf.update(np.array([1.0], dtype=np.float32))
        with self.assertRaises(TypeError):
            bit_buf.extend(np.array([[1.0]], dtype=np.float32))

        bit_avg_buf = BitAveragingRingBuffer.build(
            n=2, init_value=np.array([0b00000000], dtype=np.uint8)
        )
        with self.assertRaises(TypeError):
            bit_avg_buf.update(np.array([1.0], dtype=np.float32))
        with self.assertRaises(TypeError):
            bit_avg_buf.extend(np.array([[1.0]], dtype=np.float32))


if __name__ == "__main__":
    _ = unittest.main()
