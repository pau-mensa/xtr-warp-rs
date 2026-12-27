//! NPY storage for C-contiguous primitive arrays, independent of the tensor backend.

use anyhow::{anyhow, ensure, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    U8,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl Dtype {
    pub fn element_size(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::F16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }

    fn parse(descr: &str) -> Result<Self> {
        if matches!(descr, "|u1" | "<u1" | ">u1" | "=u1") {
            return Ok(Self::U8);
        }
        let descr = descr.strip_prefix('=').or_else(|| {
            if cfg!(target_endian = "little") {
                descr.strip_prefix('<')
            } else {
                descr.strip_prefix('>')
            }
        });
        match descr {
            Some("i4") => Ok(Self::I32),
            Some("i8") => Ok(Self::I64),
            Some("f2") => Ok(Self::F16),
            Some("f4") => Ok(Self::F32),
            Some("f8") => Ok(Self::F64),
            _ => Err(anyhow!("Unsupported NPY dtype or byte order")),
        }
    }

    fn descriptor(self) -> &'static str {
        match self {
            Self::U8 => "|u1",
            Self::I32 => "<i4",
            Self::I64 => "<i8",
            Self::F16 => "<f2",
            Self::F32 => "<f4",
            Self::F64 => "<f8",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpyHeader {
    pub dtype: Dtype,
    pub shape: Vec<i64>,
    pub data_offset: u64,
    pub data_len: u64,
}

impl NpyHeader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
        Self::read(&mut file)
            .map_err(|err| anyhow!("Reading NPY header {}: {err:#}", path.display()))
    }

    /// Read only the header, validating the declared layout against the file length.
    pub fn read(file: &mut File) -> Result<Self> {
        file.seek(SeekFrom::Start(0))?;
        let file_len = file.metadata()?.len();
        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        ensure!(&magic[..6] == b"\x93NUMPY", "Invalid NPY magic");
        let (header_start, header_len) = match &magic[6..] {
            [1, 0] => {
                let mut len = [0; 2];
                file.read_exact(&mut len)?;
                (10u64, u16::from_le_bytes(len) as u64)
            },
            [2, 0] | [3, 0] => {
                let mut len = [0; 4];
                file.read_exact(&mut len)?;
                (12u64, u32::from_le_bytes(len) as u64)
            },
            _ => return Err(anyhow!("Unsupported NPY version {}.{}", magic[6], magic[7])),
        };
        let data_offset = header_start + header_len;
        ensure!(data_offset <= file_len, "Truncated NPY header");
        let mut header = vec![0; usize::try_from(header_len)?];
        file.read_exact(&mut header)?;
        let header = std::str::from_utf8(&header)?.trim();
        ensure!(
            header.starts_with('{') && header.ends_with('}'),
            "Invalid NPY header dictionary"
        );
        let descr = field(header, "descr")?;
        let descr = descr
            .strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .or_else(|| descr.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
            .context("NPY dtype must be a quoted string")?;
        let dtype = Dtype::parse(descr).with_context(|| format!("NPY descriptor {descr}"))?;
        ensure!(
            field(header, "fortran_order")? == "False",
            "Fortran-order NPY arrays are unsupported"
        );
        let shape_value = field(header, "shape")?;
        let dimensions = shape_value
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| anyhow!("Invalid NPY shape tuple"))?
            .trim();
        let shape: Vec<i64> = if dimensions.is_empty() {
            Vec::new()
        } else {
            ensure!(dimensions.contains(','), "Invalid NPY shape tuple");
            let dimensions = dimensions.strip_suffix(',').unwrap_or(dimensions).trim();
            dimensions
                .split(',')
                .map(|dim| dim.trim().parse::<i64>())
                .collect::<std::result::Result<_, _>>()?
        };
        ensure!(shape.iter().all(|&dim| dim >= 0), "Negative NPY dimension");
        let data_len = byte_len(&shape, dtype)?;
        ensure!(
            data_offset.checked_add(data_len) == Some(file_len),
            "NPY payload length does not match shape and dtype"
        );
        Ok(Self {
            dtype,
            shape,
            data_offset,
            data_len,
        })
    }

    /// Return the byte range for a contiguous slice along the first axis.
    pub fn row_range(&self, start: i64, count: i64) -> Result<Range<u64>> {
        let (&rows, trailing_shape) = self
            .shape
            .split_first()
            .ok_or_else(|| anyhow!("Cannot slice a scalar NPY array"))?;
        ensure!(
            start >= 0 && count >= 0 && start <= rows && count <= rows - start,
            "NPY row slice out of bounds: start={start}, count={count}, rows={rows}"
        );
        let row_bytes = byte_len(trailing_shape, self.dtype)?;
        let start = self
            .data_offset
            .checked_add(
                (start as u64)
                    .checked_mul(row_bytes)
                    .context("NPY row offset overflow")?,
            )
            .context("NPY row offset overflow")?;
        let end = start
            .checked_add(
                (count as u64)
                    .checked_mul(row_bytes)
                    .context("NPY slice length overflow")?,
            )
            .context("NPY slice end overflow")?;
        Ok(start..end)
    }

    pub(crate) fn read_integer_rows(
        &self,
        file: &mut File,
        start: i64,
        count: i64,
    ) -> Result<Vec<i64>> {
        ensure!(
            self.shape.len() == 1,
            "Expected one-dimensional integer array"
        );
        let range = self.row_range(start, count)?;
        file.seek(SeekFrom::Start(range.start))?;
        read_integer_values(BufReader::new(file), self.dtype, usize::try_from(count)?)
    }

    /// Read only the payload rows requested by the caller.
    pub fn read_rows(&self, file: &mut File, start: i64, count: i64) -> Result<Vec<u8>> {
        let range = self.row_range(start, count)?;
        let mut bytes = vec![0; usize::try_from(range.end - range.start)?];
        file.seek(SeekFrom::Start(range.start))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

fn byte_len(shape: &[i64], dtype: Dtype) -> Result<u64> {
    shape
        .iter()
        .rev()
        .try_fold(dtype.element_size(), |bytes, &dim| {
            bytes
                .checked_mul(u64::try_from(dim)?)
                .context("NPY array size overflow")
        })
}

/// NPY headers use a Python literal dictionary with primitive field values.
fn field<'a>(header: &'a str, name: &str) -> Result<&'a str> {
    let rest = header
        .split_once(&format!("'{name}'"))
        .or_else(|| header.split_once(&format!("\"{name}\"")))
        .map(|(_, rest)| rest.trim_start())
        .and_then(|rest| rest.strip_prefix(':'))
        .map(str::trim_start)
        .ok_or_else(|| anyhow!("Missing NPY field {name}"))?;
    let end = match rest.as_bytes().first() {
        Some(b'\'') => rest[1..].find('\'').map(|i| i + 2),
        Some(b'"') => rest[1..].find('"').map(|i| i + 2),
        Some(b'(') => rest.find(')').map(|i| i + 1),
        _ => rest.find([',', '}']),
    }
    .ok_or_else(|| anyhow!("Invalid NPY field {name}"))?;
    Ok(rest[..end].trim())
}

/// Write a version-1 header for an array whose payload will follow in C order.
pub fn write_header(writer: &mut impl Write, dtype: Dtype, shape: &[usize]) -> Result<()> {
    let shape_body = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let trailing_comma = if shape.len() == 1 { "," } else { "" };
    let descr = dtype.descriptor();
    let dictionary = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape_body}{trailing_comma}), }}"
    );
    let padding = (64 - (10 + dictionary.len() + 1) % 64) % 64;
    let header = format!("{dictionary}{}\n", " ".repeat(padding));
    let header_len = u16::try_from(header.len()).context("NPY header is too large")?;
    writer.write_all(b"\x93NUMPY\x01\x00")?;
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(header.as_bytes())?;
    Ok(())
}

pub(crate) fn read_integer_vector(path: &Path) -> Result<Vec<i64>> {
    let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    read_integer_payload(file).with_context(|| format!("Reading {}", path.display()))
}

pub(crate) fn read_integer_payload(mut file: File) -> Result<Vec<i64>> {
    let header = NpyHeader::read(&mut file)?;
    ensure!(
        header.shape.len() == 1,
        "Expected one-dimensional integer array"
    );
    read_integer_values(
        BufReader::new(file),
        header.dtype,
        usize::try_from(header.shape[0])?,
    )
}

fn read_integer_values(mut reader: impl Read, dtype: Dtype, count: usize) -> Result<Vec<i64>> {
    match dtype {
        Dtype::I32 => (0..count)
            .map(|_| {
                let mut value = [0; 4];
                reader.read_exact(&mut value)?;
                Ok(i32::from_ne_bytes(value) as i64)
            })
            .collect(),
        Dtype::I64 => (0..count)
            .map(|_| {
                let mut value = [0; 8];
                reader.read_exact(&mut value)?;
                Ok(i64::from_ne_bytes(value))
            })
            .collect(),
        _ => anyhow::bail!("Expected integer NPY dtype"),
    }
}

pub(crate) fn read_payload(path: &Path) -> Result<(NpyHeader, Vec<u8>)> {
    let mut file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let header = NpyHeader::read(&mut file)?;
    let bytes = header.read_rows(
        &mut file,
        0,
        *header.shape.first().context("Expected an array")?,
    )?;
    Ok((header, bytes))
}

pub(crate) fn read_floats(path: &Path, shape: &[i64]) -> Result<Vec<f32>> {
    let (header, bytes) = read_payload(path)?;
    ensure!(
        header.shape == shape,
        "Array layout changed during load: {}",
        path.display()
    );
    ensure!(
        matches!(header.dtype, Dtype::F16 | Dtype::F32 | Dtype::F64),
        "Expected floating-point dtype: {}",
        path.display()
    );
    let values = decode_f32(header.dtype, &bytes);
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Non-finite index values: {}",
        path.display()
    );
    Ok(values)
}

pub(crate) fn decode_f32(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|row| half::f16::from_bits(u16::from_ne_bytes(row.try_into().unwrap())).to_f32())
            .collect::<Vec<_>>(),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|row| f32::from_ne_bytes(row.try_into().unwrap()))
            .collect(),
        Dtype::F64 => bytes
            .chunks_exact(8)
            .map(|row| f64::from_ne_bytes(row.try_into().unwrap()) as f32)
            .collect(),
        Dtype::U8 => bytes.iter().map(|&value| f32::from(value)).collect(),
        Dtype::I32 => bytes
            .chunks_exact(4)
            .map(|value| i32::from_ne_bytes(value.try_into().unwrap()) as f32)
            .collect(),
        Dtype::I64 => bytes
            .chunks_exact(8)
            .map(|value| i64::from_ne_bytes(value.try_into().unwrap()) as f32)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_slice() -> Result<()> {
        let mut file = tempfile::tempfile()?;
        write_header(&mut file, Dtype::U8, &[3, 4])?;
        file.write_all(&[0; 12])?;
        let header = NpyHeader::read(&mut file)?;
        assert_eq!(header.dtype, Dtype::U8);
        assert_eq!(header.shape, [3, 4]);
        assert_eq!(header.data_len, 12);
        assert_eq!(
            header.row_range(1, 2)?,
            header.data_offset + 4..header.data_offset + 12
        );
        assert!(header.row_range(-1, 1).is_err());
        assert!(header.row_range(1, i64::MAX).is_err());
        file.set_len(header.data_offset + 11)?;
        assert!(NpyHeader::read(&mut file).is_err());
        Ok(())
    }

    #[test]
    fn invalid_headers_are_rejected() -> Result<()> {
        for (descr, fortran, shape) in [
            ("|u1", "False", "(1, oops)"),
            ("|u1", "False", "(-1,)"),
            ("|u1", "True", "(0,)"),
            ("<i8", "False", "(9223372036854775807, 8)"),
            ("|u1", "False", "(1,, 2)"),
        ] {
            let mut file = tempfile::tempfile()?;
            let header =
                format!("{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': {shape}, }}\n");
            file.write_all(b"\x93NUMPY\x01\x00")?;
            file.write_all(&(header.len() as u16).to_le_bytes())?;
            file.write_all(header.as_bytes())?;
            assert!(NpyHeader::read(&mut file).is_err(), "Accepted {header}");
        }
        let mut file = tempfile::tempfile()?;
        file.write_all(b"\x93NUMPY\x02\x00\xff\xff\xff\xff")?;
        assert!(NpyHeader::read(&mut file).is_err());
        Ok(())
    }
}
