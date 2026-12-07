// src/serialize.rs
//
// Saves/loads a model's parameters. Binary layout (little-endian):
//   magic "NMCR" | u32 tensor_count
//   per tensor:  u32 ndim | u64 dim * ndim | f32 value * product(dims)
//
// Weights are copied from the compute device to the host to save, and back to
// the device to load. The file is the same whichever engine trained the model.
//
// Only weights are stored, not the architecture: to load, first build a model
// with the same layers in the same order, then call `load` on it.

use crate::nn::Module;
use ndarray::{ArrayD, IxDyn};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"NMCR";

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub fn save(model: &dyn Module, path: impl AsRef<Path>) -> io::Result<()> {
    let params = model.parameters();
    let mut w = BufWriter::new(File::create(path)?);

    w.write_all(MAGIC)?;
    w.write_all(&(params.len() as u32).to_le_bytes())?;
    for p in &params {
        let data = p.data(); // device -> host
        let shape = data.shape();
        w.write_all(&(shape.len() as u32).to_le_bytes())?;
        for &d in shape {
            w.write_all(&(d as u64).to_le_bytes())?;
        }
        for &v in data.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    w.flush()
}

pub fn load(model: &dyn Module, path: impl AsRef<Path>) -> io::Result<()> {
    let params = model.parameters();
    let mut r = BufReader::new(File::open(path)?);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(bad("not a Neuromancer model file".into()));
    }

    let count = read_u32(&mut r)? as usize;
    if count != params.len() {
        return Err(bad(format!(
            "file has {count} tensors but the model has {}: architectures differ",
            params.len()
        )));
    }

    for (i, p) in params.iter().enumerate() {
        let ndim = read_u32(&mut r)? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(read_u64(&mut r)? as usize);
        }

        let expected = p.shape();
        if expected != shape {
            return Err(bad(format!(
                "tensor {i}: file shape {:?} does not match model shape {:?}",
                shape, expected
            )));
        }

        let n: usize = shape.iter().product();
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            values.push(read_f32(&mut r)?);
        }
        let arr = ArrayD::from_shape_vec(IxDyn(&shape), values)
            .map_err(|e| bad(format!("tensor {i}: {e}")))?;
        p.set_data(&arr); // host -> device
    }
    Ok(())
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
