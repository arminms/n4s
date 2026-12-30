#include <n4s/matrix.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cstddef>
#include <numbers>
#include <type_traits>

using n4s::mat3;
using n4s::mat4;

static_assert(std::is_trivially_copyable_v<mat4<float>>);

// translation is applied last, i.e. a * b applies b first
static_assert
(   mat3<float>::translation(10, 20) * mat3<float>::scaling(2, 3)
    ==  mat3<float>{2, 0, 10, 0, 3, 20, 0, 0, 1}
);
static_assert
(   mat3<float>::translation(10, 20) * std::array{1.f, 1.f}
    ==  std::array{11.f, 21.f}
);
static_assert(mat4<double>::scaling(2, 3, 4).determinant() == 24);

namespace {

template <typename T, std::size_t Dim>
void check_near
(   const std::array<T, Dim>& actual
,   const std::array<T, Dim>& expected
)
{   using Catch::Matchers::WithinAbs;
    for (std::size_t d = 0; d < Dim; ++d)
        CHECK_THAT(actual[d], WithinAbs(expected[d], 1e-5));
}

} // namespace

TEST_CASE("2D builders transform points", "[matrix]")
{   using m = mat3<float>;
    const std::array point{1.f, 2.f};
    constexpr float quarter = std::numbers::pi_v<float> / 2;

    CHECK(m::identity() * point == point);
    CHECK(m::shear(2, 3) * point == std::array{5.f, 5.f});
    check_near(m::rotation(quarter) * point, {-2.f, 1.f});
}

TEST_CASE("3D builders transform points", "[matrix]")
{   using m = mat4<double>;
    const std::array point{1., 2., 3.};
    constexpr double quarter = std::numbers::pi / 2;

    CHECK(m::translation(1, 2, 3) * point == std::array{2., 4., 6.});
    CHECK(m::scaling(2, 3, 4) * point == std::array{2., 6., 12.});
    CHECK(m::shear(1, 2, 3, 4, 5, 6) * point == std::array{9., 17., 20.});
    check_near(m::rotation_x(quarter) * point, {1., -3., 2.});
    check_near(m::rotation_y(quarter) * point, {3., 2., -1.});
    check_near(m::rotation_z(quarter) * point, {-2., 1., 3.});
    // a third of a turn about the diagonal permutes the axes; the axis need
    // not be normalized
    check_near(m::rotation({5., 5., 5.}, 4 * quarter / 3) * point, {3., 1., 2.});
    CHECK(m::rotation_x(quarter).linear() * point == m::rotation_x(quarter) * point);
}

TEST_CASE("direct and homogeneous products differ", "[matrix]")
{   const auto m = mat3<float>::translation(10, 20);

    // w = 0 is a direction, which translation leaves alone
    CHECK(m * std::array{1.f, 2.f, 0.f} == std::array{1.f, 2.f, 0.f});
    CHECK(m * std::array{1.f, 2.f, 1.f} == std::array{11.f, 22.f, 1.f});
}

TEST_CASE("points are divided by w unless the matrix is affine", "[matrix]")
{   mat3<float> m = mat3<float>::identity();
    m(2, 0) = 1;
    REQUIRE_FALSE(m.is_affine());

    CHECK(m * std::array{3.f, 8.f} == std::array{0.75f, 2.f});
    // but not in the direct product
    CHECK(m * std::array{3.f, 8.f, 1.f} == std::array{3.f, 8.f, 4.f});
}

TEST_CASE("matrix product and transpose", "[matrix]")
{   const mat3<float> a{1, 2, 3, 4, 5, 6, 7, 8, 9};
    const mat3<float> b{9, 8, 7, 6, 5, 4, 3, 2, 1};

    CHECK(a * b == mat3<float>{30, 24, 18, 84, 69, 54, 138, 114, 90});
    auto c = a;
    c *= b;
    CHECK(c == a * b);
    CHECK(a.transpose() == mat3<float>{1, 4, 7, 2, 5, 8, 3, 6, 9});
}

TEMPLATE_TEST_CASE("inverse undoes a matrix", "[matrix]", mat3<double>, mat4<double>)
{   using Catch::Matchers::WithinAbs;
    constexpr std::size_t n = sizeof(TestType::elements) / sizeof(TestType::elements[0]);

    // diagonally dominant, hence invertible, with a non-trivial last row
    TestType m;
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c)
            m(r, c) = r == c ? 20. + static_cast<double>(r)
                             : static_cast<double>((3 * r + c) % 5) - 2.;

    const auto inv = m.inverse();
    REQUIRE(inv.has_value());
    const auto product = m * *inv;
    const auto identity = TestType::identity();
    for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c)
            CHECK_THAT(product(r, c), WithinAbs(identity(r, c), 1e-12));
}

TEST_CASE("inverse of an affine matrix is exactly affine", "[matrix]")
{   using m = mat4<float>;
    const auto transform =
        m::translation(1, -2, 3) * m::rotation({1, 2, 3}, 0.7f) * m::scaling(2, 3, 5);

    const auto inv = transform.inverse();
    REQUIRE(inv.has_value());
    CHECK(inv->is_affine());
    const std::array point{4.f, 5.f, 6.f};
    check_near(*inv * (transform * point), point);
}

TEST_CASE("singular matrices have no inverse", "[matrix]")
{   const mat3<double> m{1, 2, 3, 4, 5, 6, 7, 8, 9};

    CHECK(m.determinant() == 0);
    CHECK_FALSE(m.inverse().has_value());
    CHECK_FALSE(mat4<float>::scaling(1, 0, 1).inverse().has_value());
}
