//! Consume CUDA DLPack capsules with the producer's stream dependency.

use anyhow::{ensure, Context, Result};
use pyo3::{exceptions::PyValueError, ffi, prelude::*, types::PyDict};
use std::ffi::c_void;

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
        let kwargs = PyDict::new(producer.py());
        kwargs.set_item("stream", stream)?;
        let capsule = producer.call_method("__dlpack__", (), Some(&kwargs))?;
        let owner = CapsuleOwner::consume(&capsule)?;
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
