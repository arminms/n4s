#ifndef N4S_GPU_COORDINATE_VIEW_HPP
#define N4S_GPU_COORDINATE_VIEW_HPP

#include <n4s/gpu/runtime.hpp>

#include <concepts>
#include <cstddef>

namespace n4s::gpu {

// Non-owning, trivially copyable view of SoA lanes, to be passed to kernels by
// value. Lane d starts at base + d * stride and holds size elements.
template <std::floating_point T, std::size_t Dim>
    requires (Dim >= 2 && Dim <= 4)
struct coordinate_view
{   T*          base   = nullptr;
    std::size_t size   = 0;
    std::size_t stride = 0;

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T* lane(std::size_t d) const noexcept
    {   return base + d * stride;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T* x() const noexcept
    {   return lane(0);
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T* y() const noexcept
    {   return lane(1);
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T* z() const noexcept requires (Dim >= 3)
    {   return lane(2);
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T* w() const noexcept requires (Dim == 4)
    {   return lane(3);
    }
};

} // namespace n4s::gpu

#endif // N4S_GPU_COORDINATE_VIEW_HPP
