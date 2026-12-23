"""Live DLPack producer interoperability checks in a CUDA Torch environment."""

# ruff: noqa: PT009, PT027, D101, D102, D105

import ctypes as ct
import os
import unittest

import numpy as np
from xtr_warp_cuda_probe import DenseScorer


class DLDevice(ct.Structure):
    _fields_ = [("kind", ct.c_int32), ("ordinal", ct.c_int32)]


class DLDataType(ct.Structure):
    _fields_ = [("code", ct.c_uint8), ("bits", ct.c_uint8), ("lanes", ct.c_uint16)]


class DLTensor(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("device", DLDevice),
        ("ndim", ct.c_int32),
        ("dtype", DLDataType),
        ("shape", ct.POINTER(ct.c_int64)),
        ("strides", ct.POINTER(ct.c_int64)),
        ("byte_offset", ct.c_uint64),
    ]


class ManagedTensor(ct.Structure):
    pass


class VersionedTensor(ct.Structure):
    pass


LegacyDeleter = ct.CFUNCTYPE(None, ct.POINTER(ManagedTensor))
VersionedDeleter = ct.CFUNCTYPE(None, ct.POINTER(VersionedTensor))
ManagedTensor._fields_ = [
    ("tensor", DLTensor),
    ("context", ct.c_void_p),
    ("deleter", LegacyDeleter),
]
VersionedTensor._fields_ = [
    ("major", ct.c_uint32),
    ("minor", ct.c_uint32),
    ("context", ct.c_void_p),
    ("deleter", VersionedDeleter),
    ("flags", ct.c_uint64),
    ("tensor", DLTensor),
]

capsule_new = ct.pythonapi.PyCapsule_New
capsule_new.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
capsule_new.restype = ct.py_object
capsule_name = ct.pythonapi.PyCapsule_GetName
capsule_name.argtypes = [ct.py_object]
capsule_name.restype = ct.c_char_p


class ForeignProducer:
    """Expose valid device storage with adjustable metadata and a counted deleter."""

    def __init__(  # noqa: PLR0913
        self,
        tensor,
        shape,
        *,
        byte_offset=0,
        strides=None,
        version=None,
        advertised=(2, 0),
        capsule_ordinal=0,
        dtype_code=2,
    ):
        self.storage = tensor
        self.shape = (ct.c_int64 * 2)(*shape)
        self.strides = None if strides is None else (ct.c_int64 * 2)(*strides)
        self.version = version
        self.advertised = advertised
        self.calls = 0
        self.deletions = 0
        self.capsule = None
        self.stream = None
        raw = DLTensor(
            tensor.data_ptr(),
            DLDevice(2, capsule_ordinal),
            2,
            DLDataType(dtype_code, 32, 1),
            self.shape,
            self.strides,
            byte_offset,
        )
        if version is None:
            self.callback = LegacyDeleter(self.release)
            self.managed = ManagedTensor(raw, None, self.callback)
        else:
            self.callback = VersionedDeleter(self.release)
            self.managed = VersionedTensor(*version, None, self.callback, 0, raw)

    def release(self, _managed):
        self.deletions += 1
        self.storage = None

    def __dlpack_device__(self):
        return self.advertised

    def __dlpack__(self, *, stream):
        # The test creates this tensor on its current Torch producer stream.
        import torch

        self.calls += 1
        if self.capsule is not None:
            return self.capsule
        self.stream = stream
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        torch.cuda.ExternalStream(stream).wait_event(event)
        name = b"dltensor" if self.version is None else b"dltensor_versioned"
        self.capsule = capsule_new(ct.byref(self.managed), name, None)
        return self.capsule

    def consumed_name(self):
        return b"used_dltensor" if self.version is None else b"used_dltensor_versioned"


@unittest.skipUnless(
    os.environ.get("XTR_CUDA_PROBE_REQUIRE_GPU") == "1", "requires GPU"
)
class DLPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        cls.torch = torch
        cls.rng = np.random.default_rng(42)
        cls.centroids = cls.rng.standard_normal((65, 128), dtype=np.float32)
        cls.queries = cls.rng.standard_normal((6, 128), dtype=np.float32)

    def test_ephemeral_producer_on_nondefault_stream(self):
        torch = self.torch
        scorer = DenseScorer(self.centroids)
        expected = scorer.score(self.queries)[0]

        class Ephemeral:
            stream = None

            def __init__(self, version):
                self.version = version

            def __dlpack_device__(self):
                return (2, 0)

            def __dlpack__(self, *, stream):
                self.stream = stream
                # Queue work before export, then release the original object.
                # Only the consumed managed tensor keeps the allocation alive.
                torch.cuda._sleep(500_000)  # noqa: SLF001 - order an actual producer delay
                tensor = torch.from_numpy(queries).to("cuda", non_blocking=True)
                if self.version is None:
                    return tensor.__dlpack__(stream=stream)
                return tensor.__dlpack__(stream=stream, max_version=self.version)

        queries = self.queries
        for version in (None, (1, 0)):
            producer = Ephemeral(version)
            with torch.cuda.stream(torch.cuda.Stream()):
                actual = scorer.score(producer, repeats=2)[0]
            self.assertGreater(producer.stream, 2)
            np.testing.assert_array_equal(actual, expected)

    def test_offsets_versions_and_deleter(self):
        torch = self.torch
        scorer = DenseScorer(self.centroids)
        expected = scorer.score(self.queries[2:5])[0]
        for version in (None, (1, 0), (1, 2)):
            with torch.cuda.stream(torch.cuda.Stream()):
                tensor = torch.from_numpy(self.queries).to("cuda", non_blocking=True)
                source = ForeignProducer(
                    tensor,
                    (3, 128),
                    byte_offset=2 * 128 * 4,
                    strides=(128, 1),
                    version=version,
                )
                del tensor
                actual = scorer.score(source)[0]
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(source.deletions, 1)
            self.assertEqual(capsule_name(source.capsule), source.consumed_name())
            self.assertIsNone(source.storage)
            with self.assertRaises(ValueError):
                scorer.score(source)
            self.assertEqual(source.deletions, 1)

    def test_invalid_layouts_and_errors_release_ownership(self):
        torch = self.torch
        scorer = DenseScorer(self.centroids)
        tensor = torch.from_numpy(self.queries).cuda()
        cases = [
            ({"dtype_code": 0}, (6, 128)),
            ({"strides": (1, 6)}, (6, 128)),
            ({"byte_offset": 1}, (6, 128)),
            ({"capsule_ordinal": 1}, (6, 128)),
            ({"version": (2, 0)}, (6, 128)),
            ({"version": (1, 2)}, (6, 128)),
            ({}, (6, 127)),
        ]
        for kwargs, shape in cases:
            source = ForeignProducer(tensor, shape, **kwargs)
            with self.assertRaises(ValueError):
                scorer.score(source)
            self.assertEqual(source.deletions, 1)
            self.assertEqual(capsule_name(source.capsule), source.consumed_name())

        wrong_device = ForeignProducer(tensor, (6, 128), advertised=(2, 1))
        with self.assertRaises(ValueError):
            scorer.score(wrong_device)
        self.assertEqual(wrong_device.calls, 0)

        for source in (
            ForeignProducer(tensor, (1 << 25, 128)),
            ForeignProducer(torch.from_numpy(self.queries), (6, 128)),
        ):
            with self.assertRaises(RuntimeError):
                scorer.score(source)
            self.assertEqual(source.deletions, 1)

        source = ForeignProducer(tensor, (6, 128))
        with self.assertRaises(RuntimeError):
            scorer.score(source, repeats=0)
        self.assertEqual(source.deletions, 1)

        source = ForeignProducer(torch.empty((0, 128), device="cuda"), (0, 128))
        self.assertEqual(scorer.score(source)[0].shape, (0, 65))
        self.assertEqual(source.deletions, 1)


if __name__ == "__main__":
    unittest.main()
