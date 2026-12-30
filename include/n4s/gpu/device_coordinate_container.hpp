#ifndef N4S_GPU_DEVICE_COORDINATE_CONTAINER_HPP
#define N4S_GPU_DEVICE_COORDINATE_CONTAINER_HPP

#include <n4s/coordinate_container.hpp>
#include <n4s/gpu/coordinate_view.hpp>
#include <n4s/gpu/runtime.hpp>

// Empty without a GPU backend, so that CPU-only builds can include it
#if N4S_GPU_ENABLED

#include <concepts>
#include <cstddef>
#include <utility>

namespace n4s::gpu {

// Move-only owner of a device copy of a coordinate_container.
//
// upload() and download() only queue the transfers: synchronize the stream
// before reading the downloaded host data, and until then keep the host
// container alive and unmodified.
template <std::floating_point T, std::size_t Dim>
    requires (Dim >= 2 && Dim <= 4)
struct device_coordinate_container
{   using value_type = T;
    using size_type  = std::size_t;

    device_coordinate_container() noexcept = default;

    template <size_type InlineCap, size_type LaneAlign>
    explicit device_coordinate_container
    (   const coordinate_container<T, Dim, InlineCap, LaneAlign>& host
    ,   stream_t stream = nullptr
    )
    // delegating makes the destructor run if upload() throws
    :   device_coordinate_container()
    {   upload(host, stream);
    }

    device_coordinate_container(const device_coordinate_container&) = delete;
    device_coordinate_container& operator=(const device_coordinate_container&) = delete;

    device_coordinate_container(device_coordinate_container&& other) noexcept
    :   buf_{std::exchange(other.buf_, nullptr)}
    ,   size_{std::exchange(other.size_, 0)}
    ,   stride_{std::exchange(other.stride_, 0)}
    ,   alloc_elems_{std::exchange(other.alloc_elems_, 0)}
    {}

    device_coordinate_container& operator=(device_coordinate_container&& other) noexcept
    {   if (this != &other)
        {   release();
            buf_         = std::exchange(other.buf_, nullptr);
            size_        = std::exchange(other.size_, 0);
            stride_      = std::exchange(other.stride_, 0);
            alloc_elems_ = std::exchange(other.alloc_elems_, 0);
        }
        return *this;
    }

    ~device_coordinate_container()
    {   release();
    }

    // Copies all lanes in a single transfer, keeping the host's lane stride.
    // The device buffer is reallocated only if it is too small.
    template <size_type InlineCap, size_type LaneAlign>
    void upload
    (   const coordinate_container<T, Dim, InlineCap, LaneAlign>& host
    ,   stream_t stream = nullptr
    )
    {   size_ = 0; // stays empty if anything below throws
        if (host.empty())
            return;

        const size_type elems = Dim * host.lane_stride();
        if (elems > alloc_elems_)
            reallocate(elems);
        check
        (   memcpy_h2d_async(buf_, host.raw_buffer(), elems * sizeof(T), stream)
        ,   "device_coordinate_container::upload"
        );
        size_   = host.size();
        stride_ = host.lane_stride();
    }

    // Sizes the buffer for a kernel to fill, leaving its contents unspecified.
    // stride must be at least size. The buffer is reallocated only if it is
    // too small.
    void resize_for_overwrite(size_type size, size_type stride)
    {   size_ = 0; // stays empty if the allocation throws
        if (size == 0)
            return;

        if (Dim * stride > alloc_elems_)
            reallocate(Dim * stride);
        size_   = size;
        stride_ = stride;
    }

    // Resizes host to size() and copies the device data into it
    template <size_type InlineCap, size_type LaneAlign>
    void download
    (   coordinate_container<T, Dim, InlineCap, LaneAlign>& host
    ,   stream_t stream = nullptr
    )   const
    {   host.resize(size_);
        if (size_ == 0)
            return;

        if (host.lane_stride() == stride_)
            copy_to_host(host.raw_buffer(), buf_, Dim * stride_, stream);
        else // the layouts differ, so copy lane by lane
            for (size_type d = 0; d < Dim; ++d)
                copy_to_host(host.lane_data(d), buf_ + d * stride_, size_, stream);
    }

    // Views to pass by value into kernels; invalidated by reallocation
    [[nodiscard]]
    coordinate_view<T, Dim> view() noexcept
    {   return {buf_, size_, stride_};
    }

    [[nodiscard]]
    coordinate_view<const T, Dim> view() const noexcept
    {   return {buf_, size_, stride_};
    }

    [[nodiscard]]
    T* data() noexcept
    {   return buf_;
    }

    [[nodiscard]]
    const T* data() const noexcept
    {   return buf_;
    }

    [[nodiscard]]
    size_type size() const noexcept
    {   return size_;
    }

    [[nodiscard]]
    size_type lane_stride() const noexcept
    {   return stride_;
    }

private:
    void reallocate(size_type elems)
    {   release();
        void* ptr = nullptr;
        check
        (   gpu::malloc(&ptr, elems * sizeof(T))
        ,   "device_coordinate_container::reallocate"
        );
        buf_         = static_cast<T*>(ptr);
        alloc_elems_ = elems;
    }

    void release() noexcept
    {   if (buf_)
        {   (void)gpu::free(buf_); // nothing to do about a failure here
            buf_ = nullptr;
        }
        alloc_elems_ = 0;
    }

    static void copy_to_host(T* dst, const T* src, size_type elems, stream_t stream)
    {   check
        (   memcpy_d2h_async(dst, src, elems * sizeof(T), stream)
        ,   "device_coordinate_container::download"
        );
    }

    T*        buf_         = nullptr;
    size_type size_        = 0;
    size_type stride_      = 0;
    size_type alloc_elems_ = 0;
};

} // namespace n4s::gpu

#endif // N4S_GPU_ENABLED

#endif // N4S_GPU_DEVICE_COORDINATE_CONTAINER_HPP
