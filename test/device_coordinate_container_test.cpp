// Compiled as CUDA or HIP, see test/CMakeLists.txt
#include <n4s/coordinate_container.hpp>
#include <n4s/gpu/device_coordinate_container.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

// Adds 100 * (d + 1) to every element of lane d
template <typename T, std::size_t Dim>
__global__ void shift_lanes(n4s::gpu::coordinate_view<T, Dim> view)
{   const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < view.size)
        for (std::size_t d = 0; d < Dim; ++d)
            view.lane(d)[i] += static_cast<T>(100 * (d + 1));
}

namespace {

template <typename C>
void fill(C& c, std::size_t n)
{   c.clear();
    for (std::size_t i = 0; i < n; ++i)
    {   typename C::coordinate_type coord{};
        for (std::size_t d = 0; d < coord.size(); ++d)
            coord[d] = static_cast<typename C::value_type>(10 * i + d);
        c.push_back(coord);
    }
}

// Expects the values written by fill(), plus shift per lane index
template <typename C>
void check_contents(const C& c, std::size_t n, std::size_t shift = 0)
{   REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i)
    {   const auto coord = c[i];
        for (std::size_t d = 0; d < coord.size(); ++d)
        {   const auto expected = 10 * i + d + shift * (d + 1);
            CHECK(coord[d] == static_cast<typename C::value_type>(expected));
        }
    }
}

void synchronize()
{   n4s::gpu::check(n4s::gpu::stream_synchronize(nullptr), "synchronize");
}

} // namespace

TEMPLATE_TEST_CASE
(   "a kernel updates uploaded coordinates"
,   "[gpu]"
,   n4s::coords2<float>
,   n4s::coords3<float>
,   n4s::coords4<double>
)
{   using value_type = typename TestType::value_type;
    constexpr std::size_t dim = typename TestType::coordinate_type{}.size();
    constexpr unsigned block = 256;

    for (std::size_t n : {1u, 4u, 1000u})
    {   CAPTURE(n);
        TestType host;
        fill(host, n);

        n4s::gpu::device_coordinate_container<value_type, dim> dev{host};
        const auto grid = static_cast<unsigned>((n + block - 1) / block);
        shift_lanes<<<grid, block>>>(dev.view());
        n4s::gpu::check(n4s::gpu::get_last_error(), "shift_lanes");

        dev.download(host);
        synchronize();
        check_contents(host, n, 100);
    }
}

TEST_CASE("download adapts to the host's lane stride", "[gpu]")
{   n4s::coords3<float> source;
    source.reserve(100);
    fill(source, 10);
    const n4s::gpu::device_coordinate_container<float, 3> dev{source};

    n4s::coords3<float> narrower;
    n4s::coords3<float> wider;
    wider.reserve(500);
    REQUIRE(narrower.lane_stride() != dev.lane_stride());
    REQUIRE(wider.lane_stride() != dev.lane_stride());

    dev.download(narrower);
    dev.download(wider);
    synchronize();
    CHECK(narrower.lane_stride() < dev.lane_stride());
    CHECK(wider.lane_stride() > dev.lane_stride());
    check_contents(narrower, 10);
    check_contents(wider, 10);
}

TEST_CASE("upload reuses the device buffer unless it must grow", "[gpu]")
{   n4s::coords2<float> large;
    n4s::coords2<float> small;
    n4s::coords2<float> larger;
    fill(large, 100);
    fill(small, 3);
    fill(larger, 1000);

    n4s::gpu::device_coordinate_container<float, 2> dev{large};
    const float* buffer = dev.data();

    n4s::coords2<float> out;
    dev.upload(small);
    CHECK(dev.data() == buffer);
    dev.download(out);
    synchronize();
    check_contents(out, 3);

    dev.upload(larger);
    dev.download(out);
    synchronize();
    check_contents(out, 1000);
}

TEST_CASE("moving a device container transfers the buffer", "[gpu]")
{   n4s::coords3<float> host;
    fill(host, 20);
    n4s::gpu::device_coordinate_container<float, 3> source{host};
    const float* buffer = source.data();

    auto moved{std::move(source)};
    CHECK(moved.data() == buffer);
    CHECK(source.data() == nullptr);
    CHECK(source.size() == 0);

    n4s::gpu::device_coordinate_container<float, 3> target{host};
    target = std::move(moved);
    CHECK(target.data() == buffer);
    CHECK(moved.data() == nullptr);
    CHECK(moved.size() == 0);

    n4s::coords3<float> out;
    target.download(out);
    synchronize();
    check_contents(out, 20);
}

TEST_CASE("empty containers transfer as empty", "[gpu]")
{   const n4s::coords2<float> empty;
    n4s::gpu::device_coordinate_container<float, 2> dev{empty};
    CHECK(dev.size() == 0);

    n4s::coords2<float> out;
    fill(out, 8);
    dev.download(out);
    CHECK(out.empty());
}

TEST_CASE("check throws on runtime errors", "[gpu]")
{   void* ptr = nullptr;
    const auto err = n4s::gpu::malloc(&ptr, std::numeric_limits<std::size_t>::max() / 2);

    CHECK_THROWS_AS(n4s::gpu::check(err, "malloc"), std::runtime_error);
    // reset the sticky error so that later launch checks are unaffected
    CHECK(n4s::gpu::get_last_error() != n4s::gpu::success);
}
