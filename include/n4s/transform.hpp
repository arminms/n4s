#ifndef N4S_TRANSFORM_HPP
#define N4S_TRANSFORM_HPP

// Transformation of all coordinates of a coordinate_container by a matrix.
//
// A matN transforms coordsN directly, and coords(N-1) as homogeneous points
// with an implicit 1, divided by w unless the matrix is affine.
//
// Runtime transforms use AVX2/AVX-512 if the compiler flags enable them, and
// OpenMP threads for large inputs if OpenMP is enabled (e.g. -fopenmp). Within
// the inline capacity they are also usable in constant expressions.

#include <n4s/coordinate_container.hpp>
#include <n4s/matrix.hpp>
#include <n4s/simd.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace n4s {

namespace detail {

// Smallest number of coordinates worth the overhead of starting threads
inline constexpr std::size_t parallel_threshold = std::size_t{1} << 18;

// Transforms as many whole V blocks as fit in n, and returns how far it got
template
<   bool Project,
    typename V,
    typename T,
    std::size_t N,
    std::size_t Dim
>
std::size_t transform_blocks
(   const matrix<T, N>& m
,   const T* const (&in)[Dim]
,   T* const (&out)[Dim]
,   std::size_t n
)   noexcept
{   std::size_t width = 1;
    V coef[N][N]{};
    for (std::size_t r = 0; r < N; ++r)
        for (std::size_t c = 0; c < N; ++c)
            if constexpr (std::is_same_v<V, T>)
                coef[r][c] = m(r, c);
            else
                coef[r][c] = V::broadcast(m(r, c));
    if constexpr (!std::is_same_v<V, T>)
        width = V::width;

    // signed, as required by some OpenMP implementations
    const auto step = static_cast<std::ptrdiff_t>(width);
    const auto end  = static_cast<std::ptrdiff_t>(n - n % width);
    const auto block = [&](std::ptrdiff_t i)
    {   transform_at<Project>(coef, in, out, static_cast<std::size_t>(i));
    };
#ifdef _OPENMP
    // not an if() clause, which costs a parallel region even when false
    if (n >= parallel_threshold)
    {
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < end; i += step)
            block(i);
        return static_cast<std::size_t>(end);
    }
#endif
    for (std::ptrdiff_t i = 0; i < end; i += step)
        block(i);

    return static_cast<std::size_t>(end);
}

template <bool Project, typename T, std::size_t N, std::size_t Dim>
constexpr void transform_lanes
(   const matrix<T, N>& m
,   const T* const (&in)[Dim]
,   T* const (&out)[Dim]
,   std::size_t n
)   noexcept
{   std::size_t i = 0;
    if (!std::is_constant_evaluated())
    {   if constexpr (vectorizable<T>)
            i = transform_blocks<Project, simd_pack<T>>(m, in, out, n);
        else
            i = transform_blocks<Project, T>(m, in, out, n);
    }
    // the remainder, or everything at compile time
    for (; i < n; ++i)
        transform_at<Project>(m.elements, in, out, i);
}

} // namespace detail

// out = m * in. out is resized to match, and may be the same object as in.
template
<   std::floating_point T,
    std::size_t N,
    std::size_t Dim,
    std::size_t InCap,
    std::size_t InAlign,
    std::size_t OutCap,
    std::size_t OutAlign
>   requires
    (Dim == N || (Dim + 1 == N))
constexpr void transform
(   const matrix<T, N>& m
,   const coordinate_container<T, Dim, InCap, InAlign>& in
,   coordinate_container<T, Dim, OutCap, OutAlign>& out
)
{   out.resize(in.size());

    const T* src[Dim]{};
    T* dst[Dim]{};
    for (std::size_t d = 0; d < Dim; ++d)
    {   src[d] = in.lane_data(d);
        dst[d] = out.lane_data(d);
    }
    detail::with_projection<N, Dim>
    (   m.is_affine()
    ,   [&](auto project)
        {   detail::transform_lanes<decltype(project)::value>(m, src, dst, in.size());
        }
    );
}

// Takes the coordinates by value, so that m * std::move(c) reuses c's storage
template
<   std::floating_point T,
    std::size_t N,
    std::size_t Dim,
    std::size_t InlineCap,
    std::size_t LaneAlign
>   requires
    (Dim == N || (Dim + 1 == N))
[[nodiscard]]
constexpr coordinate_container<T, Dim, InlineCap, LaneAlign> operator*
(   const matrix<T, N>& m
,   coordinate_container<T, Dim, InlineCap, LaneAlign> coords
)
{   transform(m, coords, coords);
    return coords;
}

} // namespace n4s

#endif // N4S_TRANSFORM_HPP
