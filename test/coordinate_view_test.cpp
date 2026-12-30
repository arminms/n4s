#include <n4s/coordinate_container.hpp>
#include <n4s/gpu/coordinate_view.hpp>
// must be harmless without a GPU compiler
#include <n4s/gpu/device_coordinate_container.hpp>
#include <n4s/gpu/transform.hpp>

#include <catch2/catch_test_macros.hpp>

#include <type_traits>

static_assert(std::is_trivially_copyable_v<n4s::gpu::coordinate_view<float, 4>>);

TEST_CASE("view addresses the container's lanes", "[gpu][view]")
{   n4s::coords4<float> c(9);
    const n4s::gpu::coordinate_view<float, 4> view
    {   c.raw_buffer()
    ,   c.size()
    ,   c.lane_stride()
    };

    CHECK(view.x() == c.x().data());
    CHECK(view.y() == c.y().data());
    CHECK(view.z() == c.z().data());
    CHECK(view.w() == c.w().data());
}
