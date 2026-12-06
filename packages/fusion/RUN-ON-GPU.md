# Running the native M3D-C1 evaluator on a GPU

Build PCMS with CUDA, Fusion-IO 1.x (host library: it reads the M3D-C1 files),
then this package against both, and time the native rows against 1.x. Build
everything with `-DCMAKE_BUILD_TYPE=Release`: an empty `CMAKE_BUILD_TYPE`
adds no optimization flags, and unoptimized kernels make any timing
meaningless. The commands follow the self-hosted CUDA CI on SCOREC asics
(`.github/workflows/self-hosted.yml`, `spack/ci/asics-cuda`: gcc 12.3,
mpich 4.1.1, CUDA 12.1.1, A100 `cuda_arch=80`); adapt the module names
elsewhere.

## 1. Environment

```sh
source /etc/profile
module use /opt/scorec/spack/rhel9/v0201_4/lmod/linux-rhel9-x86_64/Core/
module load gcc/12.3.0-iil3lno mpich/4.1.1-xpoyz4t cuda/12.1.1-zxa4msk
export SPACK_DISABLE_LOCAL_CONFIG=1
. <spack>/share/spack/setup-env.sh          # spack v1.x, as the CI
cp <pcms>/spack/ci/asics-upstreams.yaml <spack>/etc/spack/upstreams.yaml
spack -e <pcms>/spack/ci/asics-cuda install --only-concrete --only dependencies --include-build-deps
spack env activate <pcms>/spack/ci/asics-cuda
export MPICH_CXX=$(which nvcc_wrapper) NVCC_WRAPPER_DEFAULT_COMPILER=$(which g++)
W=$HOME/fio-gpu; mkdir -p $W
```

## 2. PCMS (CUDA), installed

Omega_h is needed by the native evaluator (its Omega_h search path, and the
`LocatedElements` PCMS addition on this branch); units are optional.

```sh
cmake -S <pcms> -B $W/build-pcms -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$(which mpicxx) -DCMAKE_C_COMPILER=$(which mpicc) \
  -DCMAKE_INSTALL_PREFIX=$W/pcms \
  -DBUILD_TESTING=OFF -DPCMS_ENABLE_EXAMPLES=OFF \
  -DPCMS_ENABLE_OMEGA_H=ON -DPCMS_ENABLE_OMEGA_H_MESHFIELDS=ON \
  -DPCMS_ENABLE_UNITS=ON -DPCMS_ENABLE_SPDLOG=OFF
cmake --build $W/build-pcms -j 8 && cmake --install $W/build-pcms
```

## 3. Fusion-IO 1.x (host C++/Fortran library + HDF5)

Either with Spack (SCOREC's recipe adds the fixes that make its installed CMake
package usable; it is in https://github.com/SCOREC/scorec-spack-packages,
`spack_repo/scorec/packages/fusion_io`):

```sh
spack repo add <scorec-spack-packages>/spack_repo/scorec   # if not configured
spack install fusion-io@master ~python ~trace %gcc@12.3.0
FIO1=$(spack location -i fusion-io)
```

or from source with the environment's HDF5 (any serial or MPI HDF5 found by
pkg-config; Fusion-IO is compiled by the host compiler, not nvcc):

```sh
git clone --recursive https://github.com/nferraro/fusion-io $W/fusion-io-src
MPICH_CXX=g++ CC=mpicc CXX=mpicxx FC=mpifort cmake -S $W/fusion-io-src -B $W/build-fio1 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_INSTALL_PREFIX=$W/fio1 -DFUSIONIO_ENABLE_PYTHON=OFF -DFUSIONIO_ENABLE_TRACE=OFF
MPICH_CXX=g++ cmake --build $W/build-fio1 -j 8 && cmake --install $W/build-fio1
FIO1=$W/fio1
```

Pass the prefix as `fusionio_ROOT=$FIO1`; `find_package(fusionio)` then reads
`$FIO1/lib64/cmake/fusionio/fusionio-config.cmake` (or `lib/`), and that file
finds HDF5 through pkg-config. If HDF5 is not found, add HDF5's prefix to
`CMAKE_PREFIX_PATH` and its `lib/pkgconfig` to `PKG_CONFIG_PATH` (SCOREC's
recipe patches this).

## 4. This package (native on)

Standalone, against the PCMS installed in step 2:

```sh
cmake -S <pcms>/packages/fusion -B $W/build-fio2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$(which mpicxx) \
  -Dpcms_ROOT=$W/pcms -Dfusionio_ROOT=$FIO1 \
  -DPCMS_FUSION_ENABLE_NATIVE=ON -DPCMS_FUSION_ENABLE_NIMROD=OFF \
  -DPCMS_FUSION_TEST_DATA_DIR=$W/fusion-io-src/examples/data
cmake --build $W/build-fio2 -j 8
```

Or in the PCMS build of step 2 (build Fusion-IO 1.x first): add
`-DPCMS_ENABLE_FUSION=ON -Dfusionio_ROOT=$FIO1
-DPCMS_FUSION_TEST_DATA_DIR=$W/fusion-io-src/examples/data` to its configure;
the package's binaries are then in `$W/build-pcms/packages/fusion` (the tests
in its `test/`), and `cmake --install` installs it next to PCMS.

The test data are Fusion-IO's examples (`examples/data/m3dc1/C1.h5`, time
slices next to it).

## 5. Run and time

```sh
cd $W/build-fio2
export OMP_PROC_BIND=false
# correctness: native vs Fusion-IO 1.x (1e4 random points; values 1e-10,
# gradients/Hessians 1e-8 relative), both native searches
ctest --output-on-failure
./test/pcms_fusion_tests "Native M3D-C1*,M3D-C1*"                  # CandidateMap search (default)
PCMS_FUSION_NATIVE_SEARCH=omega_h ./test/pcms_fusion_tests "Native M3D-C1*,M3D-C1*"

# benchmarks (Catch2, hidden behind [!benchmark]): bind (ERROR / FILL),
# QueryPoints locate, evaluate, for "Fusion-IO 1.x eval loop" (host, point by
# point), "wrapped" (1.x through pcms::fusion, host) and "native" rows, on a grid of
# PCMS_FUSION_BENCH_POINTS points (default 99856); then a wrapped Interpolator
# onto a P1 grid and the 1-point cost. The 1.x and wrapped rows are slow
# (~4 s per sample for a wrapped bind).
./test/pcms_fusion_tests "[!benchmark]" --benchmark-samples 5
PCMS_FUSION_NATIVE_SEARCH=omega_h PCMS_FUSION_BENCH_NATIVE_ONLY=1 ./test/pcms_fusion_tests "[!benchmark]" --benchmark-samples 5

# batch-size sweep, native rows only, both searches
for n in 1000 10000 100000 1000000; do
  for s in candidate_map omega_h; do
    echo "== $n points, $s"
    PCMS_FUSION_BENCH_POINTS=$n PCMS_FUSION_BENCH_NATIVE_ONLY=1 PCMS_FUSION_NATIVE_SEARCH=$s \
      ./test/pcms_fusion_tests "[!benchmark]" --benchmark-samples 5 | grep -A1 native
  done
done

# field-line tracer: wrapped (1.x through pcms::fusion) vs native, with timing
D=$W/fusion-io-src/examples/data/m3dc1
time ./fio_trace -m3dc1 $D/C1.h5 -dR 0.05 -p 20 -t 20 -s 200 -pout 0 -qout 0 -timing
time ./fio_trace -m3dc1 $D/C1.h5 -dR 0.05 -p 20 -t 20 -s 200 -pout 0 -qout 0 -timing -native
PCMS_FUSION_NATIVE_SEARCH=omega_h ./fio_trace -m3dc1 $D/C1.h5 -dR 0.05 -p 20 -t 20 -s 200 -pout 0 -qout 0 -timing -native

# tracer benchmark: 1000 lines, all inside the mesh, 40 transits (16004 RK4
# stages); wrapped, native (CandidateMap search) and native (Omega_h search)
B="-m3dc1 $D/C1.h5 -R0 1.5 -Z0 0 -dR 0.0004 -p 1000 -t 40 -s 100 -timing"
mkdir -p wrapped native omega_h
(cd wrapped && ../fio_trace $B)
(cd native && ../fio_trace $B -native)
(cd omega_h && PCMS_FUSION_NATIVE_SEARCH=omega_h ../fio_trace $B -native)
```

With `-timing` the tracer prints, per rank, the number of point evaluations
and the time spent locating the RK4 stages' points (`locate`), evaluating
the field there (`evaluate`), advancing the lines (`RK4 updates`), and
copying to and from the device (`upload`: the seeds; `download`: each
plane's punctures and, at the end, the lines' results), and writing
`fio_trace.bp` with ADIOS2 (`output`). Each phase is fenced, so it does not
absorb the device work of the one before. The lines stay on the device, a
lost line masked inactive: within the step loop the host only copies each
plane's punctures. The three runs must report the same number of point
evaluations and lose the same lines; their `fio_trace.bp` (punctures and q)
agree to the evaluators' round-off amplified by the tracing (up to about 1e-4 relative after 40 transits). Use seeds
inside the mesh to time it: with the example's `-dR 0.05 -p 1000` only
about 23 of the 1000 seeds are inside (the mesh ends at R = 2.94); the
others are lost in the first stage and dropped from the batch after the
first transit, which leaves too few lines to time a GPU.

What the rows measure: the points are copied to the device once, before the
timed regions, and every benchmark fences, so the native rows are completed
device work without host<->device copies of points or values. The "Fusion-IO
1.x eval loop" and "wrapped" rows run on the host (the wrapped
ones copy the points to the host at bind and the values back at evaluate);
"1 point" rows are the per-call cost.

Compare GPU and 1.x with large batches (1e4 to 1e6 points; the default 1e5
grid, or the sweep above): "native evaluate" and "native locate" against
"Fusion-IO 1.x eval loop" (same points, values equal to ~1e-15 relative), and
the two native searches' "native bind" / "native locate" rows against each
other. Small batches are kernel-launch bound on a GPU by design: the tracer
advances all its field lines together, one batched evaluation per RK4 stage,
so with `-p 1` to `-p 8` every stage is a few tiny kernels; use many lines
(e.g. `-p 1000`) to time the GPU. `nsys profile ./test/pcms_fusion_tests
"[!benchmark]"` names the kernels (`M3DC1NativeEvaluator`, `M3DC1Binding::*`).

Knobs (internal, for comparisons only): `PCMS_FUSION_NATIVE_SEARCH=omega_h`
selects the Omega_h geometry's search for new binds (default: the
CandidateMap search); `PCMS_FUSION_NATIVE_SEARCH_TOLERANCE=<distance>` the
CandidateMap search's tolerance (default 1e-4 of the smallest element's a + b + c, as 1.x);
`PCMS_FUSION_BENCH_POINTS`, `PCMS_FUSION_BENCH_NATIVE_ONLY=1` the benchmark's batch
size and rows.
