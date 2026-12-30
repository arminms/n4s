# n4s

**n4s** (pronounced *enforce*) is a header-only C++20 library for storing and
transforming large sets of 2D, 3D and 4D coordinates on the CPU and on NVIDIA or
AMD GPUs.

## Features

- **`coordinate_container`** (`coords2`, `coords3`, `coords4`): a
  Structure-of-Arrays container that keeps small sets inside the object and
  moves larger ones to a single aligned heap allocation.
- **`mat3` and `mat4`**: translation, scaling, shear, rotation, transpose,
  determinant and inverse.
- **Batch transforms** using AVX/AVX2/AVX-512 and OpenMP when enabled by the
  compiler flags.
- **CUDA and HIP support**: a device container, kernel-friendly views and GPU
  transforms.
- **`constexpr`** containers and transforms, within the inline capacity.

## Requirements

- A C++20 compiler
- CMake 3.25 or newer
- Optional: OpenMP, CUDA (`nvcc`) or ROCm (`hipcc`)
- For the tests: [Catch2](https://github.com/catchorg/Catch2) v3, which is
  downloaded if it isn't installed

## Using n4s

Install n4s to a prefix:

```sh
cmake -S . -B build -DN4S_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX=/path/to/prefix
cmake --install build
```

Then discover it in a downstream project:

```cmake
find_package(n4s 0.1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE n4s::n4s)
```

Set `CMAKE_PREFIX_PATH` to the installation prefix if it is not already in
CMake's search path. The installed package is relocatable.

Alternatively, add the source tree to your project:

```cmake
add_subdirectory(path/to/n4s)
target_link_libraries(my_app PRIVATE n4s::n4s)
```

Or fetch the source using CMake:

```cmake
include(FetchContent)
FetchContent_Declare(n4s
    GIT_REPOSITORY https://github.com/arminms/n4s.git
    GIT_TAG <commit-or-tag>)
FetchContent_MakeAvailable(n4s)
target_link_libraries(my_app PRIVATE n4s::n4s)
```

Without CMake, add `include/` to the include path and compile as C++20.

## Quick start

```cpp
#include <n4s/transform.hpp>

int main()
{   n4s::coords3<float> points(1000, {1, 2, 3});
    points.push_back({4, 5, 6});

    const auto m =
        n4s::mat4<float>::translation(1, 0, 0)
    *   n4s::mat4<float>::rotation_z(0.5f);

    points = m * std::move(points); // rotates, then translates; reuses storage
    n4s::transform(m, points, points); // same operation, in place
}
```

## Coordinate containers

```cpp
template
<   std::floating_point T,
    std::size_t Dim,                // 2, 3 or 4
    std::size_t InlineCap = 4,      // coordinates stored inside the object
    std::size_t LaneAlign = 32      // lane alignment in bytes
>
struct coordinate_container;
```

`coords2<T>`, `coords3<T>` and `coords4<T>` are aliases that fix `Dim`.

Each dimension is stored in its own contiguous *lane*:

```cpp
n4s::coords2<double> c;              // empty, uses inline storage
c.push_back({1, 2});
c.push_back({3, 4});

c[0] = {5, 6};                       // write one coordinate
std::array<double, 2> p = c[1];      // read one coordinate

for (double& x : c.x())              // a lane as a std::span
    x *= 2;

c.reserve(100);                      // moves to the heap
```

- `x()`, `y()`, `z()`, `w()` and `lane(d)` return spans over the lanes.
- `data<D>()` and `lane_data(d)` return pointers to the start of a lane.
- `raw_buffer()` and `lane_stride()` describe the whole block: lane `d` starts at
  `raw_buffer() + d * lane_stride()`.
- `is_small()` tells whether the coordinates are stored inside the object.

Growing the container invalidates spans, pointers and element references.

## Matrices

Matrices are row-major and act on column vectors, so `a * b` applies `b` first.
Angles are in radians.

| Type   | As homogeneous transform | Without implicit coordinate |
|--------|--------------------------|-----------------------------|
| `mat3` | 2D points (`coords2`)    | 3D vectors (`coords3`)      |
| `mat4` | 3D points (`coords3`)    | 4D vectors (`coords4`)      |

Homogeneous points are divided by `w` unless the matrix is affine.

```cpp
#include <n4s/matrix.hpp>

const auto m =
    n4s::mat3<float>::rotation(0.5f)
*   n4s::mat3<float>::scaling(2, 2);

const std::array<float, 2> p = m * std::array<float, 2>{1, 0};

if (const auto inv = m.inverse()) // empty if the determinant is zero
{   const std::array<float, 2> q = *inv * p;
}
```

A default-constructed matrix is all zeros; use `identity()` for the identity.

## SIMD and OpenMP

Both are selected at compile time:

- SIMD is used when the compiler enables it, e.g. with `-march=native`,
  `-mavx2 -mfma`, `-mavx512f` or `/arch:AVX2`. Otherwise the code is scalar.
- With OpenMP enabled (e.g. `-fopenmp`), transforms of 262,144 (2<sup>18</sup>)
  or more coordinates run on multiple threads.

With CMake:

```cmake
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(my_app PRIVATE n4s::n4s OpenMP::OpenMP_CXX)
target_compile_options(my_app PRIVATE -march=native)
```

## GPU

The same source builds with `nvcc` or `hipcc`.

```cpp
#include <n4s/gpu/transform.hpp>

int main()
{   n4s::coords3<float> host(1'000'000, {1, 2, 3});
    const auto m = n4s::mat4<float>::rotation_z(0.5f);

    n4s::gpu::device_coordinate_container<float, 3> device(host);
    n4s::gpu::transform(m, device, device);
    device.download(host);

    // transfers and kernels are only queued until the stream is synchronized
    n4s::gpu::check(n4s::gpu::stream_synchronize(nullptr), "sync");
}
```

Compile the source file as CUDA (or HIP) in CMake:

```cmake
enable_language(CUDA) # or HIP
set_source_files_properties(main.cpp PROPERTIES LANGUAGE CUDA)
set_target_properties(my_app PROPERTIES CUDA_STANDARD 20)
```

For your own kernels, pass `device.view()`, a trivially copyable
`n4s::gpu::coordinate_view`, by value. Functions usable on both host and device
are marked `N4S_HOST_DEVICE`.

The backend follows the compiler. To call the GPU runtime from code built by a
plain C++ compiler, define `N4S_USE_CUDA` or `N4S_USE_HIP` and add the runtime's
include paths and libraries. Kernels, including `n4s::gpu::transform`, still
require `nvcc` or `hipcc`.

## Building and testing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| Option             | Default                      | Description              |
|--------------------|------------------------------|--------------------------|
| `N4S_ENABLE_TESTS` | `ON` if top-level, else `OFF` | Build the unit tests     |
| `N4S_ENABLE_CUDA`  | `OFF`                        | Build the CUDA GPU tests |
| `N4S_ENABLE_HIP`   | `OFF`                        | Build the HIP GPU tests  |

Enable only one of CUDA and HIP. GPU tests carry the `gpu` label, so
`ctest --test-dir build -L gpu` runs just those.

The `native:` tests repeat the transform tests with `-march=native` and OpenMP,
where available.
