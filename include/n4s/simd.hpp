#ifndef N4S_SIMD_HPP
#define N4S_SIMD_HPP

// Thin wrappers over the widest floating-point SIMD registers enabled by the
// compiler flags (-mavx512f, -mavx2 -mfma, -march=native, /arch:AVX2, ...).
// Without AVX there are no packs, and callers fall back to scalar code.

#include <cstddef>

// GPU device passes also see the host's ISA macros, but can't use its vectors
#if defined(__AVX__) \
    && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    #define N4S_SIMD_ENABLED 1
    #include <immintrin.h>
#else
    #define N4S_SIMD_ENABLED 0
#endif

namespace n4s::detail {

// Only defined for the types with a SIMD register
template <typename T>
struct simd_pack;

template <typename T>
concept vectorizable = requires { simd_pack<T>::width; };

#if N4S_SIMD_ENABLED

#if defined(__AVX512F__) || defined(__FMA__)
    #define N4S_SIMD_MUL_ADD(prefix, suffix, a, b, c) \
        prefix##_fmadd_##suffix(a, b, c)
#else
    #define N4S_SIMD_MUL_ADD(prefix, suffix, a, b, c) \
        prefix##_add_##suffix(prefix##_mul_##suffix(a, b), c)
#endif

// Loads and stores are unaligned ones, which cost nothing extra on aligned lanes
#define N4S_SIMD_PACK(type, register_type, prefix, suffix)                     \
    template <>                                                                \
    struct simd_pack<type>                                                     \
    {   static constexpr std::size_t width =                                   \
            sizeof(register_type) / sizeof(type);                              \
                                                                               \
        register_type value;                                                   \
                                                                               \
        [[nodiscard]]                                                          \
        static simd_pack load(const type* ptr) noexcept                        \
        {   return {prefix##_loadu_##suffix(ptr)};                             \
        }                                                                      \
                                                                               \
        void store(type* ptr) const noexcept                                   \
        {   prefix##_storeu_##suffix(ptr, value);                              \
        }                                                                      \
                                                                               \
        [[nodiscard]]                                                          \
        static simd_pack broadcast(type scalar) noexcept                       \
        {   return {prefix##_set1_##suffix(scalar)};                           \
        }                                                                      \
                                                                               \
        [[nodiscard]]                                                          \
        friend simd_pack operator*(simd_pack a, simd_pack b) noexcept          \
        {   return {prefix##_mul_##suffix(a.value, b.value)};                  \
        }                                                                      \
                                                                               \
        [[nodiscard]]                                                          \
        friend simd_pack operator/(simd_pack a, simd_pack b) noexcept          \
        {   return {prefix##_div_##suffix(a.value, b.value)};                  \
        }                                                                      \
                                                                               \
        [[nodiscard]]                                                          \
        friend simd_pack mul_add(simd_pack a, simd_pack b, simd_pack c) noexcept \
        {   return {N4S_SIMD_MUL_ADD(prefix, suffix, a.value, b.value, c.value)}; \
        }                                                                      \
    };

#if defined(__AVX512F__)
N4S_SIMD_PACK(float, __m512, _mm512, ps)
N4S_SIMD_PACK(double, __m512d, _mm512, pd)
#else
N4S_SIMD_PACK(float, __m256, _mm256, ps)
N4S_SIMD_PACK(double, __m256d, _mm256, pd)
#endif

#undef N4S_SIMD_PACK
#undef N4S_SIMD_MUL_ADD

#endif // N4S_SIMD_ENABLED

} // namespace n4s::detail

#endif // N4S_SIMD_HPP
