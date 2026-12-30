#ifndef N4S_MATRIX_HPP
#define N4S_MATRIX_HPP

#include <n4s/gpu/runtime.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>

namespace n4s {

namespace detail {

template <std::floating_point T>
[[nodiscard]]
N4S_HOST_DEVICE constexpr T mul_add(T a, T b, T c) noexcept
{   return a * b + c;
}

// V is either T or a SIMD pack of T
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename V, typename T>
[[nodiscard]]
N4S_HOST_DEVICE constexpr V load(const T* ptr) noexcept
{   if constexpr (std::is_same_v<V, T>)
        return *ptr;
    else
        return V::load(ptr);
}

#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template <typename V, typename T>
N4S_HOST_DEVICE constexpr void store(T* ptr, const V& value) noexcept
{   if constexpr (std::is_same_v<V, T>)
        *ptr = value;
    else
        value.store(ptr);
}

// The math shared by the scalar, SIMD and GPU paths: applies coef to the
// point(s) at index i of the input lanes. Points of dimension N - 1 are
// homogeneous ones with an implicit 1, and Project divides them by the
// resulting w. All inputs are read before any output is written, so that the
// input and output lanes may be the same.
#ifdef __CUDACC__
#pragma nv_exec_check_disable
#endif
template
<   bool Project,
    typename V,
    typename T,
    std::size_t N,
    std::size_t Dim
>   requires
    (Dim == N || (Dim + 1 == N))
N4S_HOST_DEVICE constexpr void transform_at
(   const V (&coef)[N][N]
,   const T* const (&in)[Dim]
,   T* const (&out)[Dim]
,   std::size_t i
)   noexcept
{   V point[Dim]{};
    for (std::size_t d = 0; d < Dim; ++d)
        point[d] = load<V>(in[d] + i);

    const auto dot = [&](std::size_t row)
    {   V sum{};
        if constexpr (Dim == N)
            sum = coef[row][0] * point[0];
        else // the last column times the implicit 1
            sum = mul_add(coef[row][0], point[0], coef[row][Dim]);
        for (std::size_t c = 1; c < Dim; ++c)
            sum = mul_add(coef[row][c], point[c], sum);
        return sum;
    };

    if constexpr (Project)
    {   const V w = dot(Dim);
        for (std::size_t r = 0; r < Dim; ++r)
            store(out[r] + i, dot(r) / w);
    }
    else
        for (std::size_t r = 0; r < Dim; ++r)
            store(out[r] + i, dot(r));
}

// Calls fn with a std::bool_constant telling whether points of dimension Dim
// have to be divided by w, so that the choice is made once and not per point
template <std::size_t N, std::size_t Dim, typename Fn>
constexpr void with_projection(bool affine, Fn fn)
{   if constexpr (Dim + 1 == N)
        if (!affine)
        {   fn(std::true_type{});
            return;
        }
    fn(std::false_type{});
}

template <typename T, std::size_t N, std::size_t Dim>
[[nodiscard]]
constexpr std::array<T, Dim> transform_point
(   const T (&coef)[N][N]
,   const std::array<T, Dim>& point
,   bool affine
)   noexcept
{   std::array<T, Dim> result{};
    const T* in[Dim]{};
    T* out[Dim]{};
    for (std::size_t d = 0; d < Dim; ++d)
    {   in[d]  = &point[d];
        out[d] = &result[d];
    }
    with_projection<N, Dim>
    (   affine
    ,   [&](auto project)
        {   transform_at<decltype(project)::value>(coef, in, out, 0);
        }
    );
    return result;
}

template <typename T, std::size_t N>
[[nodiscard]]
N4S_HOST_DEVICE constexpr T determinant(const T (&a)[N][N]) noexcept;

// Signed determinant of what remains of a without row r and column c
template <typename T, std::size_t N>
[[nodiscard]]
N4S_HOST_DEVICE constexpr T cofactor
(   const T (&a)[N][N]
,   std::size_t r
,   std::size_t c
)   noexcept
{   T rest[N - 1][N - 1]{};
    for (std::size_t i = 0; i < N - 1; ++i)
        for (std::size_t j = 0; j < N - 1; ++j)
            rest[i][j] = a[i < r ? i : i + 1][j < c ? j : j + 1];
    const T det = determinant(rest);
    return (r + c) % 2 == 0 ? det : -det;
}

template <typename T, std::size_t N>
N4S_HOST_DEVICE constexpr T determinant(const T (&a)[N][N]) noexcept
{   if constexpr (N == 2)
        return a[0][0] * a[1][1] - a[0][1] * a[1][0];
    else
    {   T det{};
        for (std::size_t c = 0; c < N; ++c)
            det += a[N - 1][c] * cofactor(a, N - 1, c);
        return det;
    }
}

} // namespace detail

// Row-major N x N transformation matrix acting on column vectors: a point p is
// transformed by m * p, and a * b applies b first, then a.
//
// A mat3 transforms 2D points (homogeneous) or 3D vectors (linear), and a mat4
// 3D points (homogeneous) or 4D vectors. Angles are in radians, and positive
// rotations follow the right-hand rule (counter-clockwise in 2D).
template <std::floating_point T, std::size_t N>
    requires (N == 3 || N == 4)
struct matrix
{   using value_type = T;
    using size_type  = std::size_t;

    // Public to keep the matrix an aggregate, initialized row by row:
    // mat3<float>{1, 0, tx, 0, 1, ty, 0, 0, 1}. Zero by default.
    T elements[N][N]{};

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T& operator()(size_type r, size_type c) noexcept
    {   return elements[r][c];
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr const T& operator()(size_type r, size_type c) const noexcept
    {   return elements[r][c];
    }

    // ---------------------------------------------------------
    // Transformations
    // ---------------------------------------------------------
    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix identity() noexcept
    {   matrix m;
        for (size_type i = 0; i < N; ++i)
            m(i, i) = T{1};
        return m;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix translation(T x, T y) noexcept requires (N == 3)
    {   matrix m = identity();
        m(0, 2) = x;
        m(1, 2) = y;
        return m;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix translation(T x, T y, T z) noexcept requires (N == 4)
    {   matrix m = identity();
        m(0, 3) = x;
        m(1, 3) = y;
        m(2, 3) = z;
        return m;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix scaling(T x, T y) noexcept requires (N == 3)
    {   matrix m = identity();
        m(0, 0) = x;
        m(1, 1) = y;
        return m;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix scaling(T x, T y, T z) noexcept requires (N == 4)
    {   matrix m = identity();
        m(0, 0) = x;
        m(1, 1) = y;
        m(2, 2) = z;
        return m;
    }

    // x' = x + xy * y, y' = y + yx * x
    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix shear(T xy, T yx) noexcept requires (N == 3)
    {   matrix m = identity();
        m(0, 1) = xy;
        m(1, 0) = yx;
        return m;
    }

    // x' = x + xy * y + xz * z, and likewise for y' and z'
    [[nodiscard]]
    N4S_HOST_DEVICE static constexpr matrix shear
    (   T xy
    ,   T xz
    ,   T yx
    ,   T yz
    ,   T zx
    ,   T zy
    )   noexcept requires (N == 4)
    {   matrix m = identity();
        m(0, 1) = xy;
        m(0, 2) = xz;
        m(1, 0) = yx;
        m(1, 2) = yz;
        m(2, 0) = zx;
        m(2, 1) = zy;
        return m;
    }

    [[nodiscard]]
    static matrix rotation(T radians) noexcept requires (N == 3)
    {   return plane_rotation(0, 1, radians);
    }

    [[nodiscard]]
    static matrix rotation_x(T radians) noexcept requires (N == 4)
    {   return plane_rotation(1, 2, radians);
    }

    [[nodiscard]]
    static matrix rotation_y(T radians) noexcept requires (N == 4)
    {   return plane_rotation(2, 0, radians);
    }

    [[nodiscard]]
    static matrix rotation_z(T radians) noexcept requires (N == 4)
    {   return plane_rotation(0, 1, radians);
    }

    // About an axis through the origin, which must not be the zero vector
    [[nodiscard]]
    static matrix rotation(const std::array<T, 3>& axis, T radians) noexcept requires (N == 4)
    {   const T length = std::hypot(axis[0], axis[1], axis[2]);
        const T x = axis[0] / length;
        const T y = axis[1] / length;
        const T z = axis[2] / length;
        const T c = std::cos(radians);
        const T s = std::sin(radians);
        const T k = T{1} - c;
        return
        {   c + x * x * k,     x * y * k - z * s, x * z * k + y * s, T{0}
        ,   y * x * k + z * s, c + y * y * k,     y * z * k - x * s, T{0}
        ,   z * x * k - y * s, z * y * k + x * s, c + z * z * k,     T{0}
        ,   T{0},              T{0},              T{0},              T{1}
        };
    }

    // ---------------------------------------------------------
    // Properties and derived matrices
    // ---------------------------------------------------------

    // Whether the last row is (0, ..., 0, 1), so that w stays 1
    [[nodiscard]]
    N4S_HOST_DEVICE constexpr bool is_affine() const noexcept
    {   for (size_type c = 0; c < N - 1; ++c)
            if (elements[N - 1][c] != T{0})
                return false;
        return elements[N - 1][N - 1] == T{1};
    }

    // Upper-left 3x3 block, i.e. without the translation
    [[nodiscard]]
    N4S_HOST_DEVICE constexpr matrix<T, 3> linear() const noexcept requires (N == 4)
    {   matrix<T, 3> m;
        for (size_type r = 0; r < 3; ++r)
            for (size_type c = 0; c < 3; ++c)
                m(r, c) = elements[r][c];
        return m;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr matrix transpose() const noexcept
    {   matrix m;
        for (size_type r = 0; r < N; ++r)
            for (size_type c = 0; c < N; ++c)
                m(r, c) = elements[c][r];
        return m;
    }

    [[nodiscard]]
    N4S_HOST_DEVICE constexpr T determinant() const noexcept
    {   return detail::determinant(elements);
    }

    // Empty if the determinant is zero. There is no tolerance, so rounding may
    // let a nearly singular matrix through.
    [[nodiscard]]
    constexpr std::optional<matrix> inverse() const noexcept
    {   matrix adjugate;
        for (size_type r = 0; r < N; ++r)
            for (size_type c = 0; c < N; ++c)
                adjugate(r, c) = detail::cofactor(elements, c, r);

        // expanding along the last row keeps affine matrices exactly affine
        T det{};
        for (size_type c = 0; c < N; ++c)
            det += elements[N - 1][c] * adjugate(c, N - 1);
        if (det == T{0})
            return std::nullopt;

        for (size_type r = 0; r < N; ++r)
            for (size_type c = 0; c < N; ++c)
                adjugate(r, c) /= det;
        return adjugate;
    }

    // ---------------------------------------------------------
    // Operators
    // ---------------------------------------------------------
    [[nodiscard]]
    N4S_HOST_DEVICE friend constexpr matrix operator*(const matrix& a, const matrix& b) noexcept
    {   matrix m;
        for (size_type r = 0; r < N; ++r)
            for (size_type c = 0; c < N; ++c)
                for (size_type k = 0; k < N; ++k)
                    m(r, c) += a(r, k) * b(k, c);
        return m;
    }

    N4S_HOST_DEVICE constexpr matrix& operator*=(const matrix& other) noexcept
    {   return *this = *this * other;
    }

    [[nodiscard]]
    friend constexpr bool operator==(const matrix&, const matrix&) = default;

    [[nodiscard]]
    friend constexpr std::array<T, N> operator*
    (   const matrix& m
    ,   const std::array<T, N>& vector
    )   noexcept
    {   return detail::transform_point(m.elements, vector, true);
    }

    // Transforms a point of dimension N - 1, dividing by w unless m is affine
    [[nodiscard]]
    friend constexpr std::array<T, N - 1> operator*
    (   const matrix& m
    ,   const std::array<T, N - 1>& point
    )   noexcept
    {   return detail::transform_point(m.elements, point, m.is_affine());
    }

private:
    // Rotates axis i towards axis j
    [[nodiscard]]
    static matrix plane_rotation(size_type i, size_type j, T radians) noexcept
    {   const T c = std::cos(radians);
        const T s = std::sin(radians);
        matrix m = identity();
        m(i, i) = c;
        m(i, j) = -s;
        m(j, i) = s;
        m(j, j) = c;
        return m;
    }
};

template <std::floating_point T>
using mat3 = matrix<T, 3>;

template <std::floating_point T>
using mat4 = matrix<T, 4>;

} // namespace n4s

#endif // N4S_MATRIX_HPP
