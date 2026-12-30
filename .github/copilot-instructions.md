# Copilot Instructions for n4s

Purpose: Make AI agents immediately productive in this Modern C++ header-only library, named n4s and procnounced enforce, for a coordinate container (coordinate_container and the name of the generic template class with coords2, coords3, coords4 specializations) class in c++20 that can store arbitrary number of 2, 3 or 4 dimensional coordinates along with matrix3x3 (n4s::mat3) and matrix44 (n4s::mat4) classes for 2D/3D transformations.
When the number of coordinates is small, e.g. one or two, it should be be on stack (compile time) and when is more, it should be heap based (runtime).

## Big Picture
- **Library type:** Header-only CMake `INTERFACE` target `n4s::n4s` exposing headers under `include/n4s/**`. No compiled sources.
- **Language:** C++20 (utilize Concepts, Ranges, and `std::span` heavily).
- **Parallelism:** Support heterogeneous computing. Code should be compatible with:
  - **NVIDIA CUDA** (via `nvcc`)
  - **AMD ROCm** (via `hipcc`)
  - **OpenMP** (for CPU parallelism)
- **SIMD:** Prioritize explicit SIMD optimizations (AVX2, AVX-512) or portable wrappers where applicable.

## Coding Style & Conventions
- **Naming:** Follow standard C++ library conventions (snake_case for functions/variables, PascalCase for Template Concepts).
- **Safety:** Use `[[nodiscard]]` for pure functions.
- **Error Handling:** Prefer compile-time errors (`static_assert`, `concepts`) over runtime exceptions.
- **Types:** Prefer `struct` over `class`; put public members first and use `private:` only for what follows them.
- **Formatting:** Applies to all C++ code, including tests. Indent with 4 spaces.
  - **Attributes:** Put `[[nodiscard]]` on its own line above the declaration.
  - **Braces:** For functions, types and control blocks, `{` goes on its own line, followed by three spaces and the first statement or comment. `}` aligns with `{`. Expand one-line bodies too; write empty bodies as `{}`. Namespaces are the exception: `namespace n4s {`.
  - **Single statements:** Omit braces around a single-statement `if`/`for` body. `else` goes on its own line.
  - **Wrapped lists:** For parameter lists, arguments and member initializers broken across lines, use leading commas, with `(`, `)` and `:` starting their own lines.
  - **Long template heads:** `<` and `>` start their own lines (template parameters keep trailing commas); a multi-clause `requires` puts each leading `&&` on a new line. Short heads stay on one line.

```cpp
template
<   std::floating_point T,
    std::size_t Dim
>   requires
    (Dim >= 2)
&&  (Dim <= 4)
struct example
{   constexpr example
    (   std::size_t count
    ,   T val = {}
    )
    :   size_{count}
    ,   val_{val}
    {}

    [[nodiscard]]
    constexpr T sum() const noexcept
    {   T total{};
        for (std::size_t i = 0; i < size_; ++i)
            total += val_;
        return total;
    }

private:
    std::size_t size_;
    T           val_;
};
```

## GPU & HPC Constraints
- **Portability Shim:** Call the GPU runtime only through `n4s::gpu` (`include/n4s/gpu/runtime.hpp`), use `N4S_HOST_DEVICE` for host/device functions, and keep GPU dependencies out of the host containers.
- **Device Compatibility:** When writing kernels, ensure code is portable between CUDA and HIP (e.g., use `__host__ __device__` qualifiers).
- **Memory Coalescing:** Ensure data structures are Struct-of-Arrays (SoA) friendly for GPU access.
- **Warp Divergence:** Avoid branchy code in kernels; use branchless programming techniques where possible.

## Build & Install
- **Build System:** CMake (3.25+).

## Tests
- **Switch:** `N4S_ENABLE_TESTS` (default ON). Disabled when used as a subproject (`NOT_SUBPROJECT` logic).
- **Framework:** `Catch2` v3 (fetched if missing).
- **Folder:** Use `test/` for unit tests.
- **GPU Tests:** Off by default; enable with `-DN4S_ENABLE_CUDA=ON` or `-DN4S_ENABLE_HIP=ON`.

