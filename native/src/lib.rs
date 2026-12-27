//! The CPU-heavy parts of Kestrel. Every function releases Python's lock while it computes and uses the CPUs the process
//! may run on (RAYON_NUM_THREADS sets another number of threads).
mod arrays;
mod mesh;
mod rungs;
mod triangles;
mod way;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
            PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::path::PathBuf;

/// The rows of an array of any memory layout (as_slice gives a column-major array in its own order).
fn rows<T: numpy::Element + Copy>(array: &PyReadonlyArray2<T>) -> PyResult<Vec<[T; 3]>> {
    if array.shape()[1] != 3 {
        return Err(PyValueError::new_err("expected an array of shape (n, 3)"));
    }
    Ok(array.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

type MeshArrays = (Vec<[f32; 3]>, Vec<[i32; 3]>);

fn mesh_arrays(vertices: &PyReadonlyArray2<f32>, faces: &PyReadonlyArray2<i32>) -> PyResult<MeshArrays> {
    let (vertices, faces) = (rows(vertices)?, rows(faces)?);
    if faces.iter().flatten().any(|&i| i < 0 || i as usize >= vertices.len()) {
        return Err(PyValueError::new_err("a face names a vertex that does not exist"));
    }
    Ok((vertices, faces))
}

type WayField<'py> = (Bound<'py, PyArray1<f32>>, [usize; 3], Bound<'py, PyArray1<u16>>, [f64; 3], [f64; 3]);

/// The detour fields of balls round one object: ``fields`` holds (clearance of the grid, radius of the ball, centre of the
/// place) of each. Fields of the same clearance share one grid. Returns (origin, shape, data in units of 0.1 mm, the
/// centre moved into free space, (share of the free cells in sight of it, largest detour [m], how far it moved [m])).
#[pyfunction]
fn way_fields<'py>(py: Python<'py>, vertices: PyReadonlyArray2<f32>, faces: PyReadonlyArray2<i32>,
                   fields: Vec<(f64, f64, [f64; 3])>) -> PyResult<Vec<WayField<'py>>> {
    let (vertices, faces) = mesh_arrays(&vertices, &faces)?;
    let solved = py.detach(|| {
        let mesh = mesh::Mesh::new(&vertices, &faces);
        let mut clearances: Vec<f64> = Vec::new();
        for f in &fields {
            if !clearances.contains(&f.0) {
                clearances.push(f.0);
            }
        }
        let mut solved: Vec<(usize, way::Field)> = Vec::with_capacity(fields.len());
        for clear in clearances {
            let grid = way::Grid::new(&mesh, &vertices, clear);
            solved.par_extend(fields.par_iter().enumerate().filter(|(_, f)| f.0 == clear).map(|(i, &(_, radius, raw))| {
                (i, grid.solve(raw, way::free_point(&mesh, raw, radius), radius))
            }));
        }
        solved.sort_by_key(|s| s.0);
        solved
    });
    Ok(solved
        .into_iter()
        .map(|(_, f)| (f.origin.to_vec().into_pyarray(py), f.shape, f.data.into_pyarray(py), f.centre, f.stats))
        .collect())
}

/// Of every cell of a grid the index of the nearest cell with a value of at least ``clear``, shape (cells, 3).
#[pyfunction]
fn nearest_free<'py>(py: Python<'py>, values: PyReadonlyArray3<f32>, clear: f32) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let shape = [values.shape()[0], values.shape()[1], values.shape()[2]];
    let values: Vec<f32> = values.as_array().iter().copied().collect();
    let found: Vec<i32> = way::nearest_free(&values, shape, clear).into_iter().flatten().collect();
    let count = found.len() / 3;
    found.into_pyarray(py).reshape([count, 3])
}

/// The signed distance (negative inside, at most ``limit``) to a mesh at ``low`` + ``spacing`` * (i, j, k), the cells of a
/// grid of ``shape`` one after the other.
#[pyfunction]
fn signed_grid<'py>(py: Python<'py>, vertices: PyReadonlyArray2<f32>, faces: PyReadonlyArray2<i32>, low: [f64; 3],
                    shape: [usize; 3], spacing: f64, limit: f32) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (vertices, faces) = mesh_arrays(&vertices, &faces)?;
    let grid = py.detach(|| {
        let mesh = mesh::Mesh::new(&vertices, &faces);
        let mut grid = vec![0f32; shape.iter().product()];
        grid.par_chunks_mut(shape[2]).enumerate().for_each(|(row, out)| {
            let at = |axis: usize, i: usize| (low[axis] + i as f64 * spacing) as f32;
            let (x, y) = (at(0, row / shape[1]), at(1, row % shape[1]));
            mesh.signed_row((0..shape[2]).map(|k| [x, y, at(2, k)]), spacing as f32, limit, out);
        });
        grid
    });
    Ok(grid.into_pyarray(py))
}

type Closest<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Distances (m,) from one point to each triangle (m, 3, 3) and the closest points (m, 3).
#[pyfunction]
fn closest_points<'py>(py: Python<'py>, point: [f64; 3], triangles: PyReadonlyArray3<f64>) -> PyResult<Closest<'py>> {
    if triangles.shape()[1..] != [3, 3] {
        return Err(PyValueError::new_err("expected triangles of shape (m, 3, 3)"));
    }
    let count = triangles.shape()[0];
    let (mut distances, mut points) = (Vec::with_capacity(count), Vec::with_capacity(3 * count));
    for t in triangles.as_array().outer_iter() {
        let (d, q) = triangles::closest(point, std::array::from_fn(|i| std::array::from_fn(|k| t[[i, k]])));
        distances.push(d);
        points.extend(q);
    }
    Ok((distances.into_pyarray(py), points.into_pyarray(py).reshape([count, 3])?))
}

type Rungs<'py> = (Bound<'py, PyArray2<u8>>, Bound<'py, PyArray1<bool>>);

/// The rungs (groups, cells) shared by the starts of each group and the starts (n,) kept with them; ``usable`` has the
/// shape (n, cells, rungs) and ``group`` holds numbers below ``groups``.
#[pyfunction]
fn group_rungs<'py>(py: Python<'py>, group: PyReadonlyArray1<i64>, groups: usize, usable: PyReadonlyArray3<bool>,
                    none: u8) -> PyResult<Rungs<'py>> {
    let (group, usable) = (group.as_array(), usable.as_array());
    let (Some(group), Some(flags)) = (group.as_slice(), usable.as_slice()) else {
        return Err(PyValueError::new_err("expected arrays in C order"));
    };
    let (n, cells, levels) = usable.dim();
    if group.len() != n || group.iter().any(|&g| g < 0 || g as usize >= groups) {
        return Err(PyValueError::new_err("expected one group below the number of groups per start"));
    }
    let (rungs, kept) = py.detach(|| rungs::shared(group, groups, flags, cells, levels, none));
    Ok((rungs.into_pyarray(py).reshape([groups, cells])?, kept.into_pyarray(py)))
}

fn threads(count: usize) -> PyResult<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new().num_threads(count).build().map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Writes ``arrays`` - (name, type, shape, its bytes) - to one compressed file with ``count`` threads.
#[pyfunction]
fn write_arrays(py: Python<'_>, path: PathBuf, arrays: Vec<(String, String, Vec<usize>, PyReadonlyArray1<u8>)>,
                count: usize) -> PyResult<()> {
    let arrays = arrays
        .iter()
        .map(|(name, dtype, shape, data)| Ok((name.clone(), dtype.clone(), shape.clone(), data.as_slice()?)))
        .collect::<PyResult<Vec<_>>>()?;
    let pool = threads(count)?;
    Ok(py.detach(|| pool.install(|| arrays::write(&path, &arrays)))?)
}

type Stored<'py> = (String, String, Vec<usize>, Bound<'py, PyArray1<u8>>);

/// What write_arrays wrote.
#[pyfunction]
fn read_arrays<'py>(py: Python<'py>, path: PathBuf, count: usize) -> PyResult<Vec<Stored<'py>>> {
    let pool = threads(count)?;
    let (entries, buffers) = py.detach(|| {
        let mut file = std::fs::File::open(&path)?;
        let entries = arrays::index(&mut file)?;
        let mut buffers: Vec<Vec<u8>> = entries.iter().map(|entry| vec![0u8; entry.bytes]).collect();
        pool.install(|| arrays::read(&file, &entries, buffers.iter_mut().map(|b| b.as_mut_slice()).collect()))?;
        Ok::<_, std::io::Error>((entries, buffers))
    })?;
    Ok(entries.into_iter().zip(buffers).map(|(e, b)| (e.name, e.dtype, e.shape, b.into_pyarray(py))).collect())
}

#[pymodule]
fn kestrel_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(way_fields, module)?)?;
    module.add_function(wrap_pyfunction!(nearest_free, module)?)?;
    module.add_function(wrap_pyfunction!(signed_grid, module)?)?;
    module.add_function(wrap_pyfunction!(closest_points, module)?)?;
    module.add_function(wrap_pyfunction!(group_rungs, module)?)?;
    module.add_function(wrap_pyfunction!(write_arrays, module)?)?;
    module.add_function(wrap_pyfunction!(read_arrays, module)?)
}
