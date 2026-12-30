// Built twice, see test/CMakeLists.txt: as is, and with SIMD and OpenMP
#include <n4s/transform.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <cstddef>
#include <utility>

namespace {

template <typename T, std::size_t N, std::size_t Dim>
struct transform_case
{   using value_type = T;
    using matrix_type = n4s::matrix<T, N>;
    using container_type = n4s::coordinate_container<T, Dim>;
};

// Mixes all components; projective ones keep w well away from zero
template <typename T, std::size_t N>
n4s::matrix<T, N> make_matrix(bool projective)
{   auto m = n4s::matrix<T, N>::identity();
    for (std::size_t r = 0; r < N - 1; ++r)
        for (std::size_t c = 0; c < N; ++c)
            m(r, c) = static_cast<T>((2 * r + 3 * c) % 7) / T{4} - T{0.5};
    if (projective)
    {   for (std::size_t c = 0; c < N - 1; ++c)
            m(N - 1, c) = static_cast<T>(0.01) * static_cast<T>(c + 1);
        m(N - 1, N - 1) = T{2};
    }
    return m;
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

// Compares actual with m * in, computed naively
template <typename T, std::size_t N, typename C>
void check_transformed
(   const n4s::matrix<T, N>& m
,   const C& in
,   const C& actual
)
{   constexpr std::size_t dim = typename C::coordinate_type{}.size();
    const T tolerance = sizeof(T) == 4 ? T(1e-4) : T(1e-12);

    REQUIRE(actual.size() == in.size());
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < in.size(); ++i)
    {   T point[N]{};
        point[N - 1] = T{1};
        for (std::size_t d = 0; d < dim; ++d)
            point[d] = in[i][d];

        T result[N]{};
        for (std::size_t r = 0; r < N; ++r)
            for (std::size_t c = 0; c < N; ++c)
                result[r] += m(r, c) * point[c];

        const T w = dim == N || m.is_affine() ? T{1} : result[N - 1];
        for (std::size_t d = 0; d < dim; ++d)
            if (!(std::abs(actual[i][d] - result[d] / w) <= tolerance))
                ++mismatches;
    }
    CHECK(mismatches == 0);
}

} // namespace

// Small inline arrays can be transformed at compile time
static_assert
(   []
    {   const n4s::coords2<float> c(3, {1.f, 2.f});
        const auto moved = n4s::mat3<float>::translation(10, 20) * c;
        return moved.size() == 3 && moved[2] == std::array{11.f, 22.f};
    }()
);

TEMPLATE_TEST_CASE
(   "a matrix transforms every coordinate"
,   "[transform]"
,   (transform_case<float, 3, 2>)
,   (transform_case<float, 3, 3>)
,   (transform_case<float, 4, 3>)
,   (transform_case<float, 4, 4>)
,   (transform_case<double, 3, 2>)
,   (transform_case<double, 4, 3>)
,   (transform_case<double, 4, 4>)
,   (transform_case<long double, 4, 3>)
)
{   using value_type = typename TestType::value_type;
    using container_type = typename TestType::container_type;
    constexpr std::size_t order =
        sizeof(TestType::matrix_type::elements) /
        sizeof(TestType::matrix_type::elements[0]);

    const bool projective = GENERATE(false, true);
    // around the SIMD widths, and beyond the threading threshold
    const std::size_t n = GENERATE(0, 1, 4, 5, 8, 17, 33, 300'007);
    CAPTURE(projective, n);

    const auto m = make_matrix<value_type, order>(projective);
    const auto in = make_coords<container_type>(n);

    check_transformed(m, in, m * in);

    auto in_place = in;
    n4s::transform(m, in_place, in_place);
    check_transformed(m, in, in_place);
}

TEST_CASE("transform resizes an output of another layout", "[transform]")
{   const auto m = make_matrix<float, 4>(false);
    const auto in = make_coords<n4s::coords3<float>>(20);
    n4s::coordinate_container<float, 3, 64, 64> out(100);

    n4s::transform(m, in, out);
    REQUIRE(out.size() == 20);
    for (std::size_t i = 0; i < in.size(); ++i)
        CHECK(std::as_const(out)[i] == m * in[i]);
}

TEST_CASE("an rvalue's storage is reused", "[transform]")
{   auto coords = make_coords<n4s::coords2<float>>(100);
    const float* buffer = coords.raw_buffer();

    const auto moved = n4s::mat3<float>::scaling(2, 2) * std::move(coords);
    CHECK(moved.raw_buffer() == buffer);
}

TEST_CASE("a matrix transforms a coordinate proxy", "[transform]")
{   n4s::coords2<float> c(1, {1.f, 2.f});
    const auto m = n4s::mat3<float>::translation(1, 1);

    c[0] = m * c[0];
    CHECK(std::as_const(c)[0] == std::array{2.f, 3.f});
}
