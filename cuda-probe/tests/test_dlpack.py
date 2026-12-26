"""Live DLPack producer interoperability checks against the CUDA driver."""

# ruff: noqa: PT009, PT027, D101, D102, D105

import ctypes as ct
import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from xtr_warp_cuda_probe import DenseScorer, copy_cuda_array


class CudaDriver:
    def __init__(self):
        if os.name == "nt":
            self.library = ct.WinDLL("nvcuda.dll")
        else:
            self.library = ct.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        device = ct.c_int()
        self.call("cuDeviceGet", ct.byref(device), 0)
        self.context = ct.c_void_p()
        self.call("cuDevicePrimaryCtxRetain", ct.byref(self.context), device)
        self.bind()
        self.device = device

    def call(self, operation, *args):
        result = getattr(self.library, operation)(*args)
        if result:
            raise RuntimeError(f"{operation} failed with CUDA status {result}")

    def bind(self):
        self.call("cuCtxSetCurrent", self.context)

    def close(self):
        self.call("cuDevicePrimaryCtxRelease_v2", self.device)


class DeviceArray:
    def __init__(self, driver, values):
        self.driver = driver
        self.ptr = ct.c_uint64()
        self.host = ct.c_void_p()
        self.stream = ct.c_void_p()
        self.event = ct.c_void_p()
        driver.bind()
        driver.call("cuStreamCreate", ct.byref(self.stream), 1)
        driver.call("cuEventCreate", ct.byref(self.event), 2)
        if values.nbytes:
            size = ct.c_size_t(values.nbytes)
            driver.call("cuMemAlloc_v2", ct.byref(self.ptr), size)
            driver.call("cuMemAllocHost_v2", ct.byref(self.host), size)
            ct.memmove(self.host, values.ctypes.data, values.nbytes)
            driver.call("cuMemcpyHtoDAsync_v2", self.ptr, self.host, size, self.stream)
        driver.call("cuEventRecord", self.event, self.stream)

    def data_ptr(self):
        return self.ptr.value

    def wait_on(self, stream):
        self.driver.bind()
        self.driver.call("cuStreamWaitEvent", ct.c_void_p(stream), self.event, 0)

    def close(self):
        self.driver.bind()
        if self.event:
            self.driver.call("cuEventSynchronize", self.event)
            self.driver.call("cuEventDestroy_v2", self.event)
            self.event = ct.c_void_p()
        if self.host:
            self.driver.call("cuMemFreeHost", self.host)
            self.host = ct.c_void_p()
        if self.ptr.value:
            self.driver.call("cuMemFree_v2", self.ptr)
            self.ptr = ct.c_uint64()
        if self.stream:
            self.driver.call("cuStreamDestroy_v2", self.stream)
            self.stream = ct.c_void_p()


class HostArray:
    def __init__(self, values):
        self.values = values

    def data_ptr(self):
        return self.values.ctypes.data

    def wait_on(self, stream):
        pass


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
        dtype_bits=32,
    ):
        self.storage = tensor
        self.shape = (ct.c_int64 * len(shape))(*shape)
        self.strides = None if strides is None else (ct.c_int64 * len(shape))(*strides)
        self.version = version
        self.advertised = advertised
        self.calls = 0
        self.deletions = 0
        self.capsule = None
        self.stream = None
        raw = DLTensor(
            tensor.data_ptr(),
            DLDevice(2, capsule_ordinal),
            len(shape),
            DLDataType(dtype_code, dtype_bits, 1),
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
        self.calls += 1
        if self.capsule is not None:
            return self.capsule
        self.stream = stream
        self.storage.wait_on(stream)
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
        cls.driver = CudaDriver()
        cls.rng = np.random.default_rng(42)
        cls.centroids = cls.rng.standard_normal((65, 128), dtype=np.float32)
        cls.queries = cls.rng.standard_normal((6, 128), dtype=np.float32)

    @classmethod
    def tearDownClass(cls):
        cls.driver.close()

    def test_ephemeral_producer_on_nondefault_stream(self):
        scorer = DenseScorer(self.centroids)
        expected = scorer.score(self.queries)[0]
        for version in (None, (1, 0)):
            storage = DeviceArray(self.driver, self.queries)
            self.addCleanup(storage.close)
            producer = ForeignProducer(storage, self.queries.shape, version=version)
            actual = scorer.score(producer, repeats=2)[0]
            self.assertGreater(producer.stream, 2)
            self.assertEqual(producer.deletions, 1)
            np.testing.assert_array_equal(actual, expected)

    def test_offsets_versions_and_deleter(self):
        scorer = DenseScorer(self.centroids)
        expected = scorer.score(self.queries[2:5])[0]
        for version in (None, (1, 0), (1, 2)):
            storage = DeviceArray(self.driver, self.queries)
            self.addCleanup(storage.close)
            source = ForeignProducer(
                storage,
                (3, 128),
                byte_offset=2 * 128 * 4,
                strides=(128, 1),
                version=version,
            )
            actual = scorer.score(source)[0]
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(source.deletions, 1)
            self.assertEqual(capsule_name(source.capsule), source.consumed_name())
            self.assertIsNone(source.storage)
            with self.assertRaises(ValueError):
                scorer.score(source)
            self.assertEqual(source.deletions, 1)

    def test_copy_batched_cuda_input_to_numpy(self):
        batch = self.queries.reshape(2, 3, 128).astype(np.float16)
        storage = DeviceArray(self.driver, batch)
        self.addCleanup(storage.close)
        source = ForeignProducer(storage, batch.shape, dtype_bits=16)
        actual = copy_cuda_array(source)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, batch)
        self.assertEqual(source.deletions, 1)

    def test_public_search_keeps_cuda_batches_and_ragged_queries_on_device(self):
        try:
            from xtr_warp import XTRWarp, xtr_warp_rs
        except ImportError:
            self.skipTest("requires the public CUDA wheel")
        if not hasattr(xtr_warp_rs, "CudaSearcher"):
            self.skipTest("requires the public CUDA wheel")

        documents = self.rng.standard_normal((16, 11, 128), dtype=np.float32)
        with TemporaryDirectory() as path:
            index = XTRWarp(path).create(documents, "cpu", num_partitions=4)
            index.load("cuda:0", dtype=np.float16)
            options = {"top_k": 8, "centroid_score_threshold": -1.0}
            values = self.queries.reshape(2, 3, 128)
            cases = (
                (values, values, 2, 32),
                (values.astype(np.float16), values.astype(np.float16), 2, 16),
                (values.astype(np.float64), values, 2, 64),
                (
                    (values.view(np.uint32) >> 16).astype(np.uint16),
                    ((values.view(np.uint32) >> 16) << 16).view(np.float32),
                    4,
                    16,
                ),
            )
            for data, host, code, bits in cases:
                storage = DeviceArray(self.driver, data)
                self.addCleanup(storage.close)
                producer = ForeignProducer(
                    storage, data.shape, dtype_code=code, dtype_bits=bits
                )
                expected = index.search(host, **options)
                with patch.object(
                    xtr_warp_rs, "copy_cuda_array", side_effect=AssertionError
                ):
                    self.assertEqual(index.search(producer, **options), expected)
                self.assertEqual(producer.deletions, 1)
            storage = DeviceArray(self.driver, values[0, :2])
            self.addCleanup(storage.close)
            producer = ForeignProducer(storage, (2, 128))
            expected = index.search([values[0, :2], values[1]], **options)
            with patch.object(
                xtr_warp_rs, "copy_cuda_array", side_effect=AssertionError
            ):
                self.assertEqual(
                    index.search(
                        [producer, values[1]], cuda_workspace_bytes=9_220, **options
                    ),
                    expected,
                )
            self.assertEqual(producer.deletions, 1)

            undersized = ForeignProducer(storage, (6, 128))
            with self.assertRaises(RuntimeError):
                index.search(undersized, **options)
            self.assertEqual(undersized.deletions, 1)

    def test_invalid_layouts_and_errors_release_ownership(self):
        scorer = DenseScorer(self.centroids)
        tensor = DeviceArray(self.driver, self.queries)
        self.addCleanup(tensor.close)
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
            ForeignProducer(HostArray(self.queries), (6, 128)),
        ):
            with self.assertRaises(RuntimeError):
                scorer.score(source)
            self.assertEqual(source.deletions, 1)

        source = ForeignProducer(tensor, (6, 128))
        with self.assertRaises(RuntimeError):
            scorer.score(source, repeats=0)
        self.assertEqual(source.deletions, 1)

        empty = DeviceArray(self.driver, np.empty((0, 128), dtype=np.float32))
        self.addCleanup(empty.close)
        source = ForeignProducer(empty, (0, 128))
        self.assertEqual(scorer.score(source)[0].shape, (0, 65))
        self.assertEqual(source.deletions, 1)


if __name__ == "__main__":
    unittest.main()
