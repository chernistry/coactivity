//! CPython boundary. Validation and kernel definitions live in coactivity-core.
use coactivity_core as core;
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn as_py_err(error: core::Error) -> PyErr {
    match error {
        core::Error::Invalid(_) => PyValueError::new_err(error.to_string()),
        core::Error::Overflow(_) => PyOverflowError::new_err(error.to_string()),
        core::Error::Capacity => PyMemoryError::new_err(error.to_string()),
        core::Error::Worker => PyRuntimeError::new_err(error.to_string()),
    }
}

#[pyfunction]
fn order_counts(
    py: Python<'_>,
    left: Vec<i64>,
    right: Vec<i64>,
    tolerance: u64,
) -> PyResult<(usize, usize, usize)> {
    py.detach(|| core::order_counts(&left, &right, tolerance))
        .map_err(as_py_err)
}

#[pyfunction]
fn coincidence_counts(
    py: Python<'_>,
    left: Vec<i64>,
    right: Vec<i64>,
    tolerance: u64,
) -> PyResult<usize> {
    py.detach(|| core::coincidence_counts(&left, &right, tolerance))
        .map_err(as_py_err)
}

#[pyfunction]
fn sign_tail(successes: u32, trials: u32) -> PyResult<(u64, u64)> {
    core::sign_tail(successes, trials).map_err(as_py_err)
}

type Margins = (Vec<u64>, Vec<u64>, Vec<u64>);

#[pyfunction]
fn binary_counts(
    py: Python<'_>,
    active: &[u8],
    usable: &[u8],
    shape: (usize, usize),
) -> PyResult<Margins> {
    py.detach(|| {
        let panel = core::overlap::BinaryPanel::from_bits(active, usable, shape.0, shape.1)?;
        let counts = panel.binary_counts()?;
        Ok((counts.intersection, counts.active_row, counts.support))
    })
    .map_err(as_py_err)
}

#[pyfunction]
fn jaccard_permutation_counts(
    py: Python<'_>,
    active: &[u8],
    usable: &[u8],
    shape: (usize, usize),
    shifts: Vec<usize>,
    weights: Vec<i64>,
    jobs: usize,
) -> PyResult<(Vec<i64>, Vec<bool>)> {
    py.detach(|| {
        let panel = core::overlap::BinaryPanel::from_bits(active, usable, shape.0, shape.1)?;
        let counts = panel.permutation_counts(&shifts, &weights, jobs)?;
        Ok((counts.counts, counts.eligible))
    })
    .map_err(as_py_err)
}

#[pymodule]
fn _coactivity_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", 2)?;
    m.add_function(wrap_pyfunction!(binary_counts, m)?)?;
    m.add_function(wrap_pyfunction!(jaccard_permutation_counts, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(order_counts, m)?)?;
    m.add_function(wrap_pyfunction!(coincidence_counts, m)?)?;
    m.add_function(wrap_pyfunction!(sign_tail, m)?)?;
    Ok(())
}
