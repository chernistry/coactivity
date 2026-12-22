# Optional native kernels

The base package uses Hatch and installs without Cargo. The separate
`coactivity-native` package uses maturin and PyO3. Its CPython 3.9+ stable ABI
wheel targets regular GIL builds on the platform where it was compiled.
Use Python for unsupported interpreters. The two packages own disjoint
files, so removing the extension leaves the original installation intact.

## Local build and verification

From a checkout with Rust 1.85 or newer and a virtual environment, run

```sh
python -m pip install -e '.[test]' 'maturin>=1.16,<2'
cargo test --locked --manifest-path rust/coactivity-core/Cargo.toml
python -m pytest -q tests/test_native.py
export RUSTFLAGS="--remap-path-prefix=${TMPDIR:-/tmp}=build --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$PWD=."
(cd native && maturin build --release --locked --out target/wheels && maturin sdist --out target/wheels)
python -m pip install --no-deps native/target/wheels/*.whl
python -c 'from coactivity.native import resolve_backend; print(resolve_backend("rust"))'
python -m pytest -q tests/test_native.py
```

The remapping keeps builder paths out of diagnostics inside the binary.
The native source distribution includes the kernel source and Cargo lockfile.
Keep these build products separate from the base distribution's release directory.
There is no native upload job.

## Contracts

Use `from coactivity import native`. Every kernel accepts `backend="python"`
for the reference, `"rust"` to require the compiled module, or `"auto"`
(the default) to select the extension if installed. Missing required or
incompatible extensions raise `NativeUnavailableError`. Import and runtime
failures propagate. Record `native.resolve_backend(backend)` when replaying
a result. Existing `TemporalAnalyzer` calls retain their implementation.

- `order_counts(left_us, right_us, tolerance_us=0)` compares aligned signed
  64-bit UTC microseconds. Its three counts are left first, tied, right first.
  The inclusive tolerance covers equality. Supply one pair per eligible
  observation after grouping and resolving timestamp precision.
- `coincidence_counts(left_us, right_us, tolerance_us=0)` returns the maximum
  one-to-one match count for nondecreasing event streams. A timestamp can
  participate in one match. Equal timestamps on distinct events are retained.
- `sign_tail(successes, trials)` returns the exact numerator and denominator
  for a prespecified one-sided fair-sign test with up to 63 independent trials.
  Exclude ties before forming the trial count.

The dependency-free Rust crate accepts already normalized event projections.
Its index groups projections by namespace and event ID. It
retains all contributing row numbers across repeated observation and import
clocks, and rejects conflicting projections. The caller handles full-record validation,
time-zone parsing, provenance and access checks. Only event and inferred clocks
can contribute occurrence times. Neither an observation clock nor an import
clock fills missing event times.

## Packed time series

`native.binary_counts(values)` takes a time-by-series array. Finite nonzero
bins are active and NaNs are unavailable. A second packed mask ensures
unavailable bins contribute to neither the overlap nor either margin.

```python
import numpy as np
from coactivity import native
from coactivity.core.stats_utils import sample_circular_shifts

data = np.array([[1., 0., 1.], [0., 1., np.nan], [1., 0., 0.]])
shifts, weights, seed = sample_circular_shifts(len(data), 99, random_state=7)
counts, eligible = native.jaccard_permutation_counts(
    data, shifts, weights, n_jobs=2, backend="auto"
)
assert eligible.tolist() == [True, False, False]
```

Only pairs of complete columns with a nonempty activity union are eligible.
The first column of each pair is rolled forward, exactly as in the NumPy
reference. The output is in upper-triangle order. Integer exceedances include
ties and account for every draw's multiplicity. The core owns no random state.
Rows are independently assigned to workers, capped by available parallelism,
and the reference path is serial.

Both backends of these two optional panel functions accept at most 2,048
columns and 67,108,864 cells. Permutation calls accept up to 1,000,000 shift
entries, 1 to 64 requested workers and 1,000,000,000 work units, measured as
pairs × ceiling(time bins / 64) × shift entries. Large inputs fail before
allocating the pairwise result. The original NumPy API keeps its own contract.

## Using the public Jaccard result

Use the explicit single-worker option on a `TemporalAnalyzer` instance.

```python
result = analyzer.jaccard_perm_result(perms=999, random_state=7, backend="rust")
print(result.metadata["backend"], result.metadata["native_version"])
```

The default is `backend="python"`. Only the circular-shift count changes.
NumPy retains the observed margins, seeded draws and BH/BY adjustment.
The optional path accepts up to one million draws and preflights work using
the maximum possible number of unique shifts. If the extension is missing,
an explicit Rust request fails. The tuple API retains the Python default.

## Measurement

From an editable installation with the compiled extension, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/benchmark_native.py --repeats 5
```

The benchmark compares medians across five runs and checks the p- and
q-value bytes before reporting. It times the entire Jaccard analysis including
resampling, shift generation, bit packing and output conversion. It also
measures packing and the unshifted binary counts separately. Small panels
can cost more to convert and dispatch than to process in NumPy.

A [local Linux x86-64 run](../benchmarks/results/native-jaccard.json) with
CPython 3.12.16 and one BLAS thread measured these end-to-end medians.

| Bins | Series | Draws | Python | Rust |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 10 | 9.9 ms | 8.5 ms |
| 1,440 | 12 | 200 | 22.2 ms | 12.2 ms |
| 5,760 | 24 | 1,000 | 545 ms | 87.8 ms |
| 2,880 | 48 | 4,000 | 2.34 s | 197 ms |

The benchmark uses synthetic series with 8% activity and two idle columns.
At 2,880 bins and 48 series the unshifted count alone took 1.37 ms in Python
and 2.09 ms in Rust. Keeping that step in NumPy avoids a second conversion.
These timings depend on hardware, BLAS and runner load. Recheck on the
target workload before choosing a backend.
