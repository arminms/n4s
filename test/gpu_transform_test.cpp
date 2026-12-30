// Compiled as CUDA or HIP, see test/CMakeLists.txt
#include <n4s/gpu/transform.hpp>
#include <n4s/transform.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <cstddef>

namespace {

void synchronize()
{   n4s::gpu::check(n4s::gpu::stream_synchronize(nullptr), "synchronize");
}

template <typename C>
C make_coords(std::size_t n)
{   C c(n);
    for (std::size_t d = 0; d < typename C::coordinate_type{}.size(); ++d)
        for (std::size_t i = 0; i < n; ++i)
            c.lane_data(d)[i] =
                static_cast<typename C::value_type>((i * (d + 3)) % 41) / 4 - 5;
    return c;
}

// Allows for the rounding differences between host and device
template <typename C>
void check_near(const C& actual, const C& expected)
{   using value_type = typename C::value_type;
    const auto tolerance = static_cast<value_type>(sizeof(value_type) == 4 ? 1e-4 : 1e-12);

    REQUIRE(actual.size() == expected.size());
    std::size_t mismatches = 0;
    for (std::size_t d = 0; d < typename C::coordinate_type{}.size(); ++d)
        for (std::size_t i = 0; i < actual.size(); ++i)
            if (!(std::abs(actual.lane(d)[i] - expected.lane(d)[i]) <= tolerance))
                ++mismatches;
    CHECK(mismatches == 0);
}

template <typename T, std::size_t N, std::size_t Dim>
struct transform_case
{   using value_type = T;
    static constexpr std::size_t order = N;
    static constexpr std::size_t dim = Dim;
};

} // namespace

TEMPLATE_TEST_CASE
(   "the GPU transforms like the host"
,   "[gpu][transform]"
,   (transform_case<float, 3, 2>)
,   (transform_case<float, 3, 3>)
,   (transform_case<float, 4, 3>)
,   (transform_case<double, 4, 4>)
)
{   using T = typename TestType::value_type;
    constexpr std::size_t order = TestType::order;
    constexpr std::size_t dim = TestType::dim;
    using container_type = n4s::coordinate_container<T, dim>;

    const bool projective = GENERATE(false, true);
    auto m = n4s::matrix<T, order>::identity();
    m(0, 1) = T{0.5};
    m(1, 0) = T{-2};
    m(0, order - 1) = T{3};
    if (projective)
    {   m(order - 1, 0) = static_cast<T>(0.01);
        m(order - 1, order - 1) = T{2};
    }

    for (std::size_t n : {1u, 1000u, 100'003u})
    {   CAPTURE(projective, n);
        const auto host = make_coords<container_type>(n);
        const auto expected = m * host;

        n4s::gpu::device_coordinate_container<T, dim> in{host};
        n4s::gpu::device_coordinate_container<T, dim> out;
        container_type result;

        n4s::gpu::transform(m, in, out);
        out.download(result);
        synchronize();
        check_near(result, expected);

        n4s::gpu::transform(m, in, in);
        in.download(result);
        synchronize();
        check_near(result, expected);
    }
}

TEST_CASE("views can be transformed", "[gpu][transform]")
{   const auto host = make_coords<n4s::coords2<float>>(300);
    const auto m = n4s::mat3<float>::translation(1, 2);
    n4s::gpu::device_coordinate_container<float, 2> dev{host};

    // a mutable view as input
    n4s::gpu::transform(m, dev.view(), dev.view());
    n4s::coords2<float> result;
    dev.download(result);
    synchronize();
    check_near(result, m * host);
}

TEST_CASE("transforming nothing yields nothing", "[gpu][transform]")
{   const n4s::gpu::device_coordinate_container<float, 3> empty;
    n4s::gpu::device_coordinate_container<float, 3> out{n4s::coords3<float>(8)};

    n4s::gpu::transform(n4s::mat4<float>::identity(), empty, out);
    CHECK(out.size() == 0);
}
