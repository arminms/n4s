#ifndef N4S_COORDINATE_CONTAINER_HPP
#define N4S_COORDINATE_CONTAINER_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <utility>

namespace n4s {

namespace detail {

// Rounds n up so that a lane of n elements ends on an Align boundary
template <typename T, std::size_t Align>
[[nodiscard]]
constexpr std::size_t pad_lane(std::size_t n) noexcept
{   constexpr std::size_t block = Align / sizeof(T);
    return (n + block - 1) / block * block;
}

} // namespace detail

// Structure-of-Arrays container of Dim-dimensional coordinates.
//
// Up to InlineCap coordinates are stored inside the object; beyond that all
// lanes share a single heap allocation. In both cases lane d starts at
// raw_buffer() + d * lane_stride() and is aligned to LaneAlign bytes.
//
// Usable in constant expressions as long as it never exceeds InlineCap.
template
<   std::floating_point T,
    std::size_t Dim,
    std::size_t InlineCap = 4,
    std::size_t LaneAlign = 32 // 32 bytes for AVX2, 64 for AVX-512
>   requires
    (Dim >= 2 && Dim <= 4)
&&  (InlineCap > 0)
&&  (std::has_single_bit(LaneAlign))
&&  (LaneAlign % sizeof(T) == 0)
struct coordinate_container
{   using value_type      = T;
    using size_type       = std::size_t;
    using coordinate_type = std::array<T, Dim>;

    // Proxy for reading/writing a single coordinate. Like std::span, constness
    // of the proxy does not propagate to the elements. Assignment writes through
    // to the container. The proxy stays valid across reallocations, but a T&
    // obtained from it does not.
    struct reference
    {   reference(const reference&) = default;

        constexpr const reference& operator= (const coordinate_type& coord) const noexcept
        {   for (size_type d = 0; d < Dim; ++d)
                (*this)[d] = coord[d];
            return *this;
        }

        constexpr reference& operator=(const reference& other) noexcept
        {   *this = static_cast<coordinate_type>(other);
            return *this;
        }

        constexpr T& operator[](size_type d) const noexcept
        {   return owner_->ptrs_[d][index_];
        }

        constexpr operator coordinate_type() const noexcept
        {   return std::as_const(*owner_)[index_];
        }

    private:
        friend struct coordinate_container;

        // Takes a reference so that `c[i] = {0, 0}` cannot match this constructor
        constexpr reference(coordinate_container& owner, size_type index) noexcept
        :   owner_{&owner}
        ,   index_{index}
        {}

        coordinate_container* owner_;
        size_type             index_;
    };

    constexpr coordinate_container() noexcept
    {   bind_inline();
    }
    constexpr explicit coordinate_container
    (   size_type count
    ,   const coordinate_type& val = {}
    )
    :   coordinate_container()
    {   resize(count, val);
    }

    constexpr coordinate_container(const coordinate_container& other)
    :   coordinate_container()
    {   reserve(other.size_);
        size_ = other.size_;
        copy_lanes(other);
    }

    constexpr coordinate_container(coordinate_container&& other) noexcept
    :   coordinate_container()
    {   take(other);
    }

    constexpr coordinate_container& operator=(const coordinate_container& other)
    {   if (this != &other)
        {   // copy first, so *this is untouched if the allocation throws
            *this = coordinate_container(other);
        }
        return *this;
    }

    constexpr coordinate_container& operator=(coordinate_container&& other) noexcept
    {   if (this != &other)
        {   release_heap();
            take(other);
        }
        return *this;
    }

    constexpr ~coordinate_container()
    {   release_heap();
    }

    // ---------------------------------------------------------
    // Lane access (primary interface for SIMD/GPU)
    // ---------------------------------------------------------
    template <size_type D>
        requires (D < Dim)
    [[nodiscard]]
    constexpr T* data() noexcept
    {   return std::assume_aligned<LaneAlign>(ptrs_[D]);
    }

    template <size_type D>
        requires (D < Dim)
    [[nodiscard]]
    constexpr const T* data() const noexcept
    {   return std::assume_aligned<LaneAlign>(ptrs_[D]);
    }

    [[nodiscard]]
    constexpr T* lane_data(size_type d) noexcept
    {   return ptrs_[d];
    }

    [[nodiscard]]
    constexpr const T* lane_data(size_type d) const noexcept
    {   return ptrs_[d];
    }

    [[nodiscard]]
    constexpr std::span<T> lane(size_type d) noexcept
    {   return {ptrs_[d], size_};
    }

    [[nodiscard]]
    constexpr std::span<const T> lane(size_type d) const noexcept
    {   return {ptrs_[d], size_};
    }

    [[nodiscard]]
    constexpr std::span<T> x() noexcept
    {   return lane(0);
    }

    [[nodiscard]]
    constexpr std::span<T> y() noexcept
    {   return lane(1);
    }

    [[nodiscard]]
    constexpr std::span<T> z() noexcept requires (Dim >= 3)
    {   return lane(2);
    }

    [[nodiscard]]
    constexpr std::span<T> w() noexcept requires (Dim == 4)
    {   return lane(3);
    }

    [[nodiscard]]
    constexpr std::span<const T> x() const noexcept
    {   return lane(0);
    }

    [[nodiscard]]
    constexpr std::span<const T> y() const noexcept
    {   return lane(1);
    }

    [[nodiscard]]
    constexpr std::span<const T> z() const noexcept requires (Dim >= 3)
    {   return lane(2);
    }

    [[nodiscard]]
    constexpr std::span<const T> w() const noexcept requires (Dim == 4)
    {   return lane(3);
    }

    // Whole block of Dim * lane_stride() elements, e.g. for a single cudaMemcpy
    [[nodiscard]]
    constexpr T* raw_buffer() noexcept
    {   return ptrs_[0];
    }

    [[nodiscard]]
    constexpr const T* raw_buffer() const noexcept
    {   return ptrs_[0];
    }

    [[nodiscard]]
    constexpr size_type lane_stride() const noexcept
    {   return stride_;
    }

    // ---------------------------------------------------------
    // Single-coordinate access
    // ---------------------------------------------------------
    [[nodiscard]]
    constexpr reference operator[](size_type i) noexcept
    {   return {*this, i};
    }

    [[nodiscard]]
    constexpr coordinate_type operator[](size_type i) const noexcept
    {   coordinate_type out{};
        for (size_type d = 0; d < Dim; ++d)
            out[d] = ptrs_[d][i];
        return out;
    }

    // ---------------------------------------------------------
    // Size and capacity
    // ---------------------------------------------------------
    [[nodiscard]]
    constexpr size_type size() const noexcept
    {   return size_;
    }

    [[nodiscard]]
    constexpr bool empty() const noexcept
    {   return size_ == 0;
    }

    [[nodiscard]]
    constexpr size_type capacity() const noexcept
    {   return capacity_;
    }

    [[nodiscard]]
    constexpr bool is_small() const noexcept
    {   return heap_buf_ == nullptr;
    }

    [[nodiscard]]
    static constexpr size_type max_size() noexcept
    {   constexpr auto max_bytes =
            static_cast<size_type>(std::numeric_limits<std::ptrdiff_t>::max());
        // leave room for lane padding
        return max_bytes / (Dim * sizeof(T)) - LaneAlign / sizeof(T);
    }

    constexpr void push_back(const coordinate_type& coord)
    {   if (size_ == capacity_)
            grow(capacity_ * 2);
        for (size_type d = 0; d < Dim; ++d)
            ptrs_[d][size_] = coord[d];
        ++size_;
    }

    constexpr void reserve(size_type new_cap)
    {   if (new_cap > capacity_)
            grow(new_cap);
    }

    constexpr void resize(size_type new_size, const coordinate_type& val = {})
    {   reserve(new_size);
        if (new_size > size_)
            for (size_type d = 0; d < Dim; ++d)
                std::fill_n(ptrs_[d] + size_, new_size - size_, val[d]);
        size_ = new_size;
    }

    constexpr void clear() noexcept
    {   size_ = 0;
    }

private:
    static constexpr size_type inline_stride_ = detail::pad_lane<T, LaneAlign>(InlineCap);

    constexpr void bind_inline() noexcept
    {   heap_buf_ = nullptr;
        capacity_ = InlineCap;
        stride_   = inline_stride_;
        for (size_type d = 0; d < Dim; ++d)
            ptrs_[d] = inline_buf_ + d * inline_stride_;
    }

    constexpr void bind_heap(T* buf, size_type cap, size_type stride) noexcept
    {   heap_buf_ = buf;
        capacity_ = cap;
        stride_   = stride;
        for (size_type d = 0; d < Dim; ++d)
            ptrs_[d] = buf + d * stride;
    }

    constexpr void release_heap() noexcept
    {   if (heap_buf_)
        {   ::operator delete(heap_buf_, std::align_val_t{LaneAlign});
            heap_buf_ = nullptr;
        }
    }

    void grow(size_type new_cap)
    {   if (new_cap > max_size())
            throw std::bad_array_new_length{};
        const size_type new_stride = detail::pad_lane<T, LaneAlign>(new_cap);
        const size_type total      = Dim * new_stride;
        T* buf = static_cast<T*>
        (   ::operator new(total * sizeof(T), std::align_val_t{LaneAlign})
        );
        // zero unused slots so that whole-block copies never read indeterminate values
        std::uninitialized_fill_n(buf, total, T{});

        for (size_type d = 0; d < Dim; ++d)
            std::copy_n(ptrs_[d], size_, buf + d * new_stride);

        release_heap();
        bind_heap(buf, new_cap, new_stride);
    }

    constexpr void copy_lanes(const coordinate_container& other) noexcept
    {   for (size_type d = 0; d < Dim; ++d)
            std::copy_n(other.ptrs_[d], size_, ptrs_[d]);
    }

    // Steals other's contents; *this must not own a heap buffer
    constexpr void take(coordinate_container& other) noexcept
    {   size_ = other.size_;
        if (other.is_small())
        {   // inline lanes can't be stolen, ptrs_ must keep pointing into *this
            bind_inline();
            copy_lanes(other);
        }
        else
        {   bind_heap(other.heap_buf_, other.capacity_, other.stride_);
            other.bind_inline();
        }
        other.size_ = 0;
    }

    // aligned so that SIMD loads also work on the inline lanes
    alignas(LaneAlign) T inline_buf_[Dim * inline_stride_]{};

    T*        heap_buf_ = nullptr;
    T*        ptrs_[Dim]{};
    size_type size_     = 0;
    size_type capacity_ = InlineCap;
    size_type stride_   = inline_stride_;
};

template <std::floating_point T, std::size_t InlineCap = 4, std::size_t LaneAlign = 32>
using coords2 = coordinate_container<T, 2, InlineCap, LaneAlign>;

template <std::floating_point T, std::size_t InlineCap = 4, std::size_t LaneAlign = 32>
using coords3 = coordinate_container<T, 3, InlineCap, LaneAlign>;

template <std::floating_point T, std::size_t InlineCap = 4, std::size_t LaneAlign = 32>
using coords4 = coordinate_container<T, 4, InlineCap, LaneAlign>;

} // namespace n4s

#endif // N4S_COORDINATE_CONTAINER_HPP
