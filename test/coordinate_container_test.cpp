#include <n4s/coordinate_container.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

namespace {

// A distinct value for every (coordinate, dimension) pair
template <typename C>
typename C::coordinate_type make_coord(std::size_t i)
{   typename C::coordinate_type coord{};
    for (std::size_t d = 0; d < coord.size(); ++d)
        coord[d] = static_cast<typename C::value_type>(10 * i + d);
    return coord;
}

template <typename C>
C make_container(std::size_t n)
{   C c;
    for (std::size_t i = 0; i < n; ++i)
        c.push_back(make_coord<C>(i));
    return c;
}

template <typename C>
void check_contents(const C& c, std::size_t n)
{   REQUIRE(c.size() == n);
    for (std::size_t i = 0; i < n; ++i)
        CHECK(c[i] == make_coord<C>(i));
}

template <std::size_t Align, typename C>
void check_layout(C& c)
{   for (std::size_t d = 0; d < typename C::coordinate_type{}.size(); ++d)
    {   CHECK(reinterpret_cast<std::uintptr_t>(c.lane_data(d)) % Align == 0);
        CHECK(c.lane_data(d) == c.raw_buffer() + d * c.lane_stride());
    }
    CHECK(c.lane_stride() >= c.capacity());
}

constexpr float constexpr_round_trip()
{   n4s::coords3<float> a;
    a.push_back({1, 2, 3});
    a.push_back({4, 5, 6});
    auto b = a;
    auto c = std::move(b);
    c[0] = c[1];

    float sum = 0;
    for (std::size_t d = 0; d < 3; ++d)
        for (float v : c.lane(d))
            sum += v;
    return sum;
}
static_assert(constexpr_round_trip() == 30);

} // namespace

TEMPLATE_TEST_CASE
(   "push_back moves from inline to heap storage"
,   "[coords]"
,   n4s::coords2<float>
,   n4s::coords3<float>
,   n4s::coords4<float>
,   n4s::coords2<double>
,   n4s::coords3<double>
,   n4s::coords4<double>
)
{   TestType c;
    CHECK(c.empty());
    CHECK(c.is_small());

    for (std::size_t i = 0; i < 4; ++i)
        c.push_back(make_coord<TestType>(i));
    CHECK(c.is_small());
    check_contents(c, 4);

    for (std::size_t i = 4; i < 100; ++i)
        c.push_back(make_coord<TestType>(i));
    CHECK_FALSE(c.is_small());
    check_contents(c, 100);
}

TEST_CASE("lanes are aligned and contiguous", "[coords]")
{   SECTION("32-byte alignment")
    {   n4s::coords3<float> c(3);
        check_layout<32>(c);
        c.resize(37);
        check_layout<32>(c);
    }
    SECTION("64-byte alignment")
    {   n4s::coords4<double, 2, 64> c(2);
        check_layout<64>(c);
        c.resize(13);
        check_layout<64>(c);
    }
}

TEST_CASE("named lanes view the matching dimension", "[coords]")
{   auto c = make_container<n4s::coords4<float>>(6);

    CHECK(c.x().size() == 6);
    CHECK(c.x()[5] == 50);
    CHECK(c.y()[5] == 51);
    CHECK(c.z()[5] == 52);
    CHECK(c.w()[5] == 53);
    CHECK(c.data<3>() == c.w().data());
    CHECK(std::as_const(c).z().data() == c.data<2>());
}

TEST_CASE("resize and reserve keep existing coordinates", "[coords]")
{   using coords = n4s::coords3<float>;
    auto c = make_container<coords>(2);

    c.reserve(20);
    CHECK(c.capacity() == 20);
    check_contents(c, 2);

    c.resize(30, {7, 8, 9});
    REQUIRE(c.size() == 30);
    CHECK(std::as_const(c)[1] == make_coord<coords>(1));
    CHECK(std::as_const(c)[2] == coords::coordinate_type{7, 8, 9});
    CHECK(std::as_const(c)[29] == coords::coordinate_type{7, 8, 9});

    c.resize(2);
    check_contents(c, 2);

    // slots exposed again by growing are refilled
    c.resize(3);
    CHECK(std::as_const(c)[2] == coords::coordinate_type{});

    c.clear();
    CHECK(c.empty());
}

TEST_CASE("oversized requests throw and leave the container intact", "[coords]")
{   using coords = n4s::coords2<float>;
    auto c = make_container<coords>(3);

    CHECK_THROWS_AS(c.reserve(coords::max_size() + 1), std::bad_array_new_length);
    CHECK_THROWS_AS(c.resize(static_cast<std::size_t>(-1)), std::bad_array_new_length);
    check_contents(c, 3);
}

TEST_CASE("copies are deep", "[coords]")
{   using coords = n4s::coords3<float>;

    for (std::size_t n : {0u, 3u, 50u})
    {   CAPTURE(n);
        auto source = make_container<coords>(n);

        coords copy{source};
        check_contents(copy, n);
        CHECK(copy.raw_buffer() != source.raw_buffer());

        for (std::size_t m : {2u, 80u})
        {   CAPTURE(m);
            auto target = make_container<coords>(m);
            target = source;
            check_contents(target, n);
            CHECK(target.raw_buffer() != source.raw_buffer());
            CHECK(target.is_small() == (n <= 4));
        }

        auto& alias = source;
        source = alias;
        check_contents(source, n);
    }
}

TEST_CASE("moves leave the source empty and reusable", "[coords]")
{   using coords = n4s::coords3<float>;

    for (std::size_t n : {0u, 3u, 50u})
    {   CAPTURE(n);
        auto source = make_container<coords>(n);
        const float* buffer = source.raw_buffer();
        const bool small = source.is_small();

        coords moved{std::move(source)};
        check_contents(moved, n);
        // heap buffers are stolen, inline ones must be copied
        CHECK((moved.raw_buffer() == buffer) == !small);
        CHECK(source.empty());
        CHECK(source.is_small());

        auto target = make_container<coords>(80);
        target = std::move(moved);
        check_contents(target, n);
        CHECK(target.is_small() == small);
        CHECK(moved.empty());

        moved.push_back(make_coord<coords>(0));
        check_contents(moved, 1);
    }
}

TEST_CASE("operator[] proxy reads and writes through", "[coords]")
{   using coords = n4s::coords2<float>;
    auto c = make_container<coords>(4);

    c[0][1] = 42;
    CHECK(c.y()[0] == 42);

    // braces holding zeros must not be mistaken for a proxy
    c[1] = {0, 0};
    CHECK(std::as_const(c)[1] == coords::coordinate_type{0, 0});

    // proxy to proxy copies the values rather than rebinding
    c[2] = c[3];
    CHECK(std::as_const(c)[2] == make_coord<coords>(3));
    auto ref = c[0];
    ref = c[3];
    CHECK(std::as_const(c)[0] == make_coord<coords>(3));

    // pushing an element of the container itself survives reallocation
    c.push_back(c[3]);
    CHECK_FALSE(c.is_small());
    CHECK(std::as_const(c)[4] == make_coord<coords>(3));
}
