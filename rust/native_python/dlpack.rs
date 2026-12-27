//! Consume CUDA DLPack capsules with the producer's stream dependency.

use crate::backend::cuda::{query::QueryFormat, CudaRuntime};
use anyhow::{ensure, Context, Result};
use cuda_core::{
    memory::memcpy_dtoh_async, sys, CudaContext, IntoResult, PinnedHostBuffer, Stream,
};
use numpy::{ndarray::IxDyn, PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::{exceptions::PyValueError, ffi, prelude::*, types::PyDict};
use std::ffi::c_void;
use std::sync::Arc;

const CUDA_DEVICE: i32 = 2;
const FLOAT_DTYPE: u8 = 2;

#[repr(C)]
struct DlDevice {
    kind: i32,
    ordinal: i32,
}

#[repr(C)]
struct DlDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct DlTensor {
    data: *mut c_void,
    device: DlDevice,
    ndim: i32,
    dtype: DlDataType,
    shape: *const i64,
    strides: *const i64,
    byte_offset: u64,
}

#[repr(C)]
struct ManagedTensor {
    tensor: DlTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut ManagedTensor)>,
}

#[repr(C)]
struct VersionedTensor {
    major: u32,
    minor: u32,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut VersionedTensor)>,
    flags: u64,
    tensor: DlTensor,
}

enum CapsuleOwner {
    Legacy(*mut ManagedTensor),
    Versioned(*mut VersionedTensor),
}

impl CapsuleOwner {
    fn consume(capsule: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = capsule.py();
        // DLPack capsule names select the C ABI. Rename before establishing
        // ownership, so the producer's capsule destructor stops owning it.
        unsafe {
            if ffi::PyCapsule_IsValid(capsule.as_ptr(), c"dltensor".as_ptr()) != 0 {
                let ptr = ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"dltensor".as_ptr());
                if ffi::PyCapsule_SetName(capsule.as_ptr(), c"used_dltensor".as_ptr()) != 0 {
                    return Err(PyErr::fetch(py));
                }
                Ok(Self::Legacy(ptr.cast()))
            } else if ffi::PyCapsule_IsValid(capsule.as_ptr(), c"dltensor_versioned".as_ptr()) != 0
            {
                let ptr =
                    ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"dltensor_versioned".as_ptr());
                if ffi::PyCapsule_SetName(capsule.as_ptr(), c"used_dltensor_versioned".as_ptr())
                    != 0
                {
                    return Err(PyErr::fetch(py));
                }
                Ok(Self::Versioned(ptr.cast()))
            } else {
                Err(PyValueError::new_err(
                    "Expected an unconsumed DLPack capsule",
                ))
            }
        }
    }

    fn tensor(&self) -> Result<&DlTensor> {
        // The DLPack producer guarantees that its managed tensor remains valid
        // until its deleter is invoked. A versioned tensor's header and
        // deleter have stable offsets across major versions.
        unsafe {
            match *self {
                Self::Legacy(ptr) => Ok(&(*ptr).tensor),
                Self::Versioned(ptr) => {
                    ensure!((*ptr).major == 1, "Unsupported DLPack major version");
                    ensure!(
                        (*ptr).minor < 2 || !(*ptr).tensor.strides.is_null(),
                        "DLPack 1.2+ requires explicit strides"
                    );
                    Ok(&(*ptr).tensor)
                },
            }
        }
    }
}

impl Drop for CapsuleOwner {
    fn drop(&mut self) {
        unsafe {
            match *self {
                Self::Legacy(ptr) => {
                    if let Some(deleter) = (*ptr).deleter {
                        deleter(ptr);
                    }
                },
                Self::Versioned(ptr) => {
                    if let Some(deleter) = (*ptr).deleter {
                        deleter(ptr);
                    }
                },
            }
        }
    }
}

fn consume_from_producer(producer: &Bound<'_, PyAny>, stream: usize) -> PyResult<CapsuleOwner> {
    let kwargs = PyDict::new(producer.py());
    kwargs.set_item("stream", stream)?;
    let capsule = producer.call_method("__dlpack__", (), Some(&kwargs))?;
    CapsuleOwner::consume(&capsule)
}

/// Read a contiguous DLPack array into the FP32 host representation used by the
/// public API. The producer's allocation stays alive through the copy fence.
pub(super) fn copy_cuda_to_numpy<'py>(
    producer: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let (device, ordinal) = producer
        .call_method0("__dlpack_device__")?
        .extract::<(i32, i32)>()?;
    if device != CUDA_DEVICE || ordinal < 0 {
        return Err(PyValueError::new_err("Expected a CUDA DLPack input"));
    }
    let context =
        CudaContext::new(ordinal as usize).map_err(|error| super::runtime_error(error.into()))?;
    let stream = context
        .new_stream()
        .map_err(|error| super::runtime_error(error.into()))?;
    let owner = consume_from_producer(producer, stream.cu_stream() as usize)?;
    let (shape, ptr, bytes, code, bits) = array_layout(&owner, device, ordinal)
        .map_err(|error| PyValueError::new_err(format!("{error:#}")))?;
    let mut values = Vec::new();
    if bytes != 0 {
        let mut staging = PinnedHostBuffer::<u8>::zeroed(&context, bytes)
            .map_err(|error| super::runtime_error(error.into()))?;
        context
            .bind_to_thread()
            .map_err(|error| super::runtime_error(error.into()))?;
        // SAFETY: the validated producer range and the pinned destination
        // remain alive until the stream fence. The producer received the
        // destination stream through the DLPack exchange.
        let copy =
            unsafe { memcpy_dtoh_async(staging.as_mut_ptr(), ptr, bytes, stream.cu_stream()) };
        if let Err(error) = stream.synchronize() {
            if copy.is_ok() {
                std::mem::forget((owner, staging, stream));
            }
            return Err(super::runtime_error(error.into()));
        }
        copy.map_err(|error| super::runtime_error(error.into()))?;
        let raw = staging.as_slice();
        if code == 4 {
            values = raw
                .chunks_exact(2)
                .map(|item| {
                    half::bf16::from_bits(u16::from_ne_bytes(item.try_into().unwrap())).to_f32()
                })
                .collect();
        } else {
            use crate::storage::npy::{decode_f32, Dtype};
            let dtype = match bits {
                16 => Dtype::F16,
                32 => Dtype::F32,
                64 => Dtype::F64,
                _ => unreachable!("Validated float dtype"),
            };
            values = decode_f32(dtype, raw);
        }
    }
    PyArray1::from_vec(producer.py(), values).reshape(IxDyn(&shape))
}

fn array_layout(
    owner: &CapsuleOwner,
    device: i32,
    ordinal: i32,
) -> Result<(Vec<usize>, u64, usize, u8, u8)> {
    let tensor = owner.tensor()?;
    ensure!(
        tensor.device.kind == device && tensor.device.ordinal == ordinal,
        "DLPack capsule device mismatch"
    );
    ensure!(
        matches!(tensor.ndim, 2 | 3) && !tensor.shape.is_null(),
        "Expected a 2D or 3D DLPack array"
    );
    let (code, bits) = (tensor.dtype.code, tensor.dtype.bits);
    ensure!(
        tensor.dtype.lanes == 1 && matches!((code, bits), (FLOAT_DTYPE, 16 | 32 | 64) | (4, 16)),
        "Expected a floating-point DLPack array"
    );
    let ndim = tensor.ndim as usize;
    // SAFETY: the capsule owns ndim valid entries in its shape and
    // in its optional stride array until the consumer calls the deleter.
    let dims = unsafe { std::slice::from_raw_parts(tensor.shape, ndim) };
    let shape = dims
        .iter()
        .copied()
        .map(usize::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let items = shape.iter().try_fold(1usize, |count, &dim| {
        count.checked_mul(dim).context("DLPack shape overflow")
    })?;
    if items == 0 {
        return Ok((shape, 0, 0, code, bits));
    }
    if !tensor.strides.is_null() {
        let strides = unsafe { std::slice::from_raw_parts(tensor.strides, ndim) };
        let mut stride = 1usize;
        for (&dim, &step) in shape.iter().zip(strides).rev() {
            ensure!(
                step >= 0 && (dim == 1 || usize::try_from(step)? == stride),
                "DLPack input must be C-contiguous"
            );
            stride *= dim;
        }
    }
    let item_width = usize::from(bits / 8);
    let bytes = items
        .checked_mul(item_width)
        .context("DLPack array size overflow")?;
    let ptr = (tensor.data as usize)
        .checked_add(usize::try_from(tensor.byte_offset)?)
        .context("DLPack byte offset overflow")?;
    ensure!(
        !tensor.data.is_null() && ptr % item_width == 0,
        "Invalid DLPack device pointer"
    );
    ptr.checked_add(bytes)
        .context("DLPack address range overflow")?;
    Ok::<_, anyhow::Error>((shape, u64::try_from(ptr)?, bytes, code, bits))
}

pub(super) struct CudaArray {
    pub(super) shape: Vec<usize>,
    pub(super) ptr: u64,
    pub(super) format: QueryFormat,
    pub(super) stream: Arc<Stream>,
    _owner: CapsuleOwner,
}

impl CudaArray {
    pub(super) fn from_producer(
        producer: &Bound<'_, PyAny>,
        runtime: &CudaRuntime,
    ) -> PyResult<Self> {
        let (device, ordinal) = producer
            .call_method0("__dlpack_device__")?
            .extract::<(i32, i32)>()?;
        if device != CUDA_DEVICE || ordinal < 0 {
            return Err(PyValueError::new_err("Expected a CUDA DLPack input"));
        }
        let stream = runtime
            .query_input_stream(ordinal as usize)
            .map_err(super::runtime_error)?;
        let owner = consume_from_producer(producer, stream.cu_stream() as usize)?;
        let (shape, ptr, bytes, code, bits) = array_layout(&owner, device, ordinal)
            .map_err(|error| PyValueError::new_err(format!("{error:#}")))?;
        if bytes != 0 {
            check_device_range(&stream, ptr, bytes, ordinal).map_err(super::runtime_error)?;
        }
        let format = match (code, bits) {
            (2, 32) => QueryFormat::F32,
            (2, 16) => QueryFormat::F16,
            (2, 64) => QueryFormat::F64,
            (4, 16) => QueryFormat::Bf16,
            _ => unreachable!("Validated floating-point dtype"),
        };
        Ok(Self {
            shape,
            ptr,
            format,
            stream,
            _owner: owner,
        })
    }
}

fn check_device_range(stream: &Stream, ptr: u64, bytes: usize, ordinal: i32) -> Result<()> {
    stream.context().bind_to_thread()?;
    let mut device = -1i32;
    let mut memory_type = 0u32;
    let mut base = 0u64;
    let mut size = 0usize;
    let mut attributes = [
        sys::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        sys::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        sys::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
        sys::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_RANGE_SIZE,
    ];
    let mut values = [
        std::ptr::from_mut(&mut device).cast(),
        std::ptr::from_mut(&mut memory_type).cast(),
        std::ptr::from_mut(&mut base).cast(),
        std::ptr::from_mut(&mut size).cast(),
    ];
    // SAFETY: the CUDA driver writes the result of each attribute to its
    // matching scalar. It validates the pointer before any kernel uses it.
    unsafe { sys::cuPointerGetAttributes(4, attributes.as_mut_ptr(), values.as_mut_ptr(), ptr) }
        .result()?;
    ensure!(
        device == ordinal && memory_type == sys::CUmemorytype_enum_CU_MEMORYTYPE_DEVICE,
        "DLPack pointer is not device memory on cuda:{ordinal}"
    );
    ensure!(
        (ptr >= base)
            && (ptr - base)
                .checked_add(bytes as u64)
                .is_some_and(|end| end <= size as u64),
        "DLPack query exceeds its CUDA allocation"
    );
    Ok(())
}

pub(super) struct CudaQueries {
    pub(super) ptr: u64,
    pub(super) rows: usize,
    _owner: CapsuleOwner,
}

impl CudaQueries {
    pub(super) fn from_producer(
        producer: &Bound<'_, PyAny>,
        ordinal: usize,
        stream: usize,
        dim: usize,
    ) -> PyResult<Self> {
        let ordinal =
            i32::try_from(ordinal).map_err(|_| PyValueError::new_err("Invalid CUDA ordinal"))?;
        let device = producer
            .call_method0("__dlpack_device__")?
            .extract::<(i32, i32)>()?;
        if device != (CUDA_DEVICE, ordinal) {
            return Err(PyValueError::new_err(format!(
                "DLPack queries must be on cuda:{ordinal}, got device {device:?}"
            )));
        }
        let owner = consume_from_producer(producer, stream)?;
        let (ptr, rows) = (|| {
            let tensor = owner.tensor()?;
            ensure!(
                tensor.device.kind == CUDA_DEVICE && tensor.device.ordinal == ordinal,
                "DLPack capsule device does not match the requested CUDA ordinal"
            );
            ensure!(
                tensor.dtype.code == FLOAT_DTYPE
                    && tensor.dtype.bits == 32
                    && tensor.dtype.lanes == 1,
                "DLPack queries must be FP32"
            );
            ensure!(
                tensor.ndim == 2 && !tensor.shape.is_null(),
                "Expected a 2D DLPack query array"
            );
            // SAFETY: the managed tensor owns shape and optional stride arrays
            // of ndim entries for its lifetime.
            let shape = unsafe { std::slice::from_raw_parts(tensor.shape, 2) };
            let rows = usize::try_from(shape[0]).context("Invalid query row count")?;
            ensure!(
                shape[1] == i64::try_from(dim)?,
                "DLPack query dimension mismatch"
            );
            if rows > 0 && !tensor.strides.is_null() {
                let strides = unsafe { std::slice::from_raw_parts(tensor.strides, 2) };
                ensure!(
                    (rows == 1 || strides[0] == shape[1])
                        && (dim == 1 || strides[1] == 1)
                        && strides.iter().all(|&stride| stride >= 0),
                    "DLPack queries must be C-contiguous"
                );
            }
            if rows == 0 {
                return Ok((0, rows));
            }
            ensure!(!tensor.data.is_null(), "Null DLPack device pointer");
            let ptr = (tensor.data as usize)
                .checked_add(usize::try_from(tensor.byte_offset)?)
                .context("DLPack byte offset overflow")?;
            ensure!(
                ptr % std::mem::align_of::<f32>() == 0,
                "Misaligned DLPack query data"
            );
            let bytes = rows
                .checked_mul(dim)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .context("DLPack query size overflow")?;
            ptr.checked_add(bytes)
                .context("DLPack address range overflow")?;
            Ok::<_, anyhow::Error>((u64::try_from(ptr)?, rows))
        })()
        .map_err(|error| PyValueError::new_err(format!("{error:#}")))?;
        Ok(Self {
            ptr,
            rows,
            _owner: owner,
        })
    }
}
