"""Run against an installed diagnostic wheel, with GPU testing opt-in."""

# Keep the installed-wheel tests free of pytest and other dependencies.
# ruff: noqa: PT009, PT027

import os
import unittest

from xtr_warp_cuda_probe import PackedDecoder, cuda_device_count


def reference(packed: bytes, nbits: int) -> bytes:
    """Independent least-significant-code-bit-first reference."""
    return bytes(
        int(f"{byte:08b}"[i : i + nbits][::-1], 2)
        for byte in packed
        for i in range(0, 8, nbits)
    )


class PackedDecoderTests(unittest.TestCase):
    """Test both widths, partial blocks, reuse and fallback."""

    def check_decoder(self, decoder: PackedDecoder) -> None:
        """Check every possible packed byte in several launch shapes."""
        for nbits in (2, 4):
            for count in (0, 1, 255, 256, 257, 1025):
                data = bytes(i % 256 for i in range(count))
                self.assertEqual(decoder.decode(data, nbits), reference(data, nbits))
        with self.assertRaises(ValueError):
            decoder.decode(b"\xff", 3)

    def test_cpu(self) -> None:
        """The installed CUDA wheel also decodes on CPU."""
        decoder = PackedDecoder("cpu")
        self.assertEqual(decoder.device, "cpu")
        self.check_decoder(decoder)

    def test_auto(self) -> None:
        """Auto chooses a compatible accelerator, or CPU if unavailable."""
        decoder = PackedDecoder()
        self.check_decoder(decoder)
        if os.environ.get("XTR_CUDA_PROBE_REQUIRE_GPU") == "1":
            self.assertTrue(decoder.device.startswith("cuda:"))

    def test_invalid_device(self) -> None:
        """Explicit invalid requests give actionable errors."""
        with self.assertRaises(ValueError):
            PackedDecoder("mps")
        with self.assertRaises(RuntimeError):
            PackedDecoder("cuda:2147483648")

    @unittest.skipUnless(
        os.environ.get("XTR_CUDA_PROBE_REQUIRE_GPU") == "1", "requires GPU"
    )
    def test_cuda(self) -> None:
        """Require a successful real driver launch and ordered result copy."""
        self.assertGreater(cuda_device_count(), 0)
        decoder = PackedDecoder("cuda:0")
        self.assertEqual(decoder.device, "cuda:0")
        self.check_decoder(decoder)


if __name__ == "__main__":
    unittest.main()
