#ifndef N4S_GPU_TRANSFORM_HPP
#define N4S_GPU_TRANSFORM_HPP

#include <n4s/gpu/coordinate_view.hpp>
#include <n4s/gpu/device_coordinate_container.hpp>
#include <n4s/gpu/runtime.hpp>
#include <n4s/matrix.hpp>

// Empty unless built by nvcc or hipcc, which are needed to compile kernels
#if N4S_GPU_ENABLED && N4S_GPU_COMPILER

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace n4s::gpu {

template <bool Project, typename T, std::size_t N, std::size_t Dim>
__global__ void transform_kernel
(   matrix<T, N> m
,   coordinate_view<const T, Dim> in
,   coordinate_view<T, Dim> out
)
{   const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= in.size)
        return;

    const T* src[Dim];
    T* dst[Dim];
    for (std::size_t d = 0; d < Dim; ++d)
    {   src[d] = in.lane(d);
        dst[d] = out.lane(d);
    }
    n4s::detail::transform_at<Project>(m.elements, src, dst, i);
}

// Queues out = m * in on the stream, with the same meaning as on the host (see
// n4s/transform.hpp). out must hold at least in.size coordinates, and may view
// the same lanes as in.
template
<   typename In,
    std::floating_point T,
    std::size_t N,
    std::size_t Dim
>   requires
    std::same_as<std::remove_const_t<In>, T>
&&  (Dim == N || (Dim + 1 == N))
void transform
(   const matrix<T, N>& m
,   coordinate_view<In, Dim> in
,   coordinate_view<T, Dim> out
,   stream_t stream = nullptr
)
{   if (in.size == 0)
        return;

    constexpr unsigned block = 256;
    const auto grid = static_cast<unsigned>((in.size + block - 1) / block);
    const coordinate_view<const T, Dim> src{in.base, in.size, in.stride};

    n4s::detail::with_projection<N, Dim>
    (   m.is_affine()
    ,   [&](auto project)
        {   constexpr bool divide = decltype(project)::value;
            transform_kernel<divide, T, N, Dim><<<grid, block, 0, stream>>>(m, src, out);
        }
    );
    check(get_last_error(), "gpu::transform");
}

// Same as above, resizing out to match in. out may be the same object as in.
template
<   std::floating_point T,
    std::size_t N,
    std::size_t Dim
>   requires
    (Dim == N || (Dim + 1 == N))
void transform
(   const matrix<T, N>& m
,   const device_coordinate_container<T, Dim>& in
,   device_coordinate_container<T, Dim>& out
,   stream_t stream = nullptr
)
{   out.resize_for_overwrite(in.size(), in.lane_stride());
    transform(m, in.view(), out.view(), stream);
}

} // namespace n4s::gpu

#endif // N4S_GPU_ENABLED && N4S_GPU_COMPILER

#endif // N4S_GPU_TRANSFORM_HPP
