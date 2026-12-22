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
export RUSTFLAGS="--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$PWD=."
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
Its index groups identical projections by namespace, source and event ID and
retains all contributing row numbers. The caller handles full-record validation,
time-zone parsing, provenance and access checks. Only event and inferred clocks
can contribute occurrence times. Neither an observation clock nor an import
clock fills missing event times.
