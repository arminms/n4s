#ifndef N4S_GPU_RUNTIME_HPP
#define N4S_GPU_RUNTIME_HPP

// CUDA/HIP portability shim.
//
// The backend follows the compiler (nvcc or hipcc). Define N4S_USE_CUDA or
// N4S_USE_HIP to choose it explicitly, e.g. to call the runtime from code built
// by a plain C++ compiler. Without either, N4S_GPU_ENABLED is 0 and no GPU
// header is included.

#include <cstddef>
#include <stdexcept>
#include <string>

#if defined(N4S_USE_CUDA) && defined(N4S_USE_HIP)
    #error "Define only one of N4S_USE_CUDA and N4S_USE_HIP"
#endif

// HIP is tested first because hipcc targeting NVIDIA also defines __CUDACC__
#if defined(N4S_USE_HIP) || \
    (!defined(N4S_USE_CUDA) && (defined(__HIPCC__) || defined(__HIP__)))
    #include <hip/hip_runtime.h>
    #define N4S_GPU_ENABLED 1
    #define N4S_GPU_API(name) hip##name
#elif defined(N4S_USE_CUDA) || defined(__CUDACC__)
    #include <cuda_runtime.h>
    #define N4S_GPU_ENABLED 1
    #define N4S_GPU_API(name) cuda##name
#else
    #define N4S_GPU_ENABLED 0
#endif

// Whether the compiler can build kernels, and the qualifiers for functions
// callable from both host and device code
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
    #define N4S_GPU_COMPILER 1
    #define N4S_HOST_DEVICE __host__ __device__
#else
    #define N4S_GPU_COMPILER 0
    #define N4S_HOST_DEVICE
#endif

#if N4S_GPU_ENABLED

namespace n4s::gpu {

using stream_t = N4S_GPU_API(Stream_t);
using error_t  = N4S_GPU_API(Error_t);

inline constexpr error_t success = N4S_GPU_API(Success);

[[nodiscard]]
inline error_t malloc(void** ptr, std::size_t bytes)
{   return N4S_GPU_API(Malloc)(ptr, bytes);
}

inline error_t free(void* ptr)
{   return N4S_GPU_API(Free)(ptr);
}

[[nodiscard]]
inline error_t memcpy_h2d_async
(   void* dst
,   const void* src
,   std::size_t bytes
,   stream_t stream
)
{   return N4S_GPU_API(MemcpyAsync)
    (   dst
    ,   src
    ,   bytes
    ,   N4S_GPU_API(MemcpyHostToDevice)
    ,   stream
    );
}

[[nodiscard]]
inline error_t memcpy_d2h_async
(   void* dst
,   const void* src
,   std::size_t bytes
,   stream_t stream
)
{   return N4S_GPU_API(MemcpyAsync)
    (   dst
    ,   src
    ,   bytes
    ,   N4S_GPU_API(MemcpyDeviceToHost)
    ,   stream
    );
}

// Blocks until all work queued on the stream has finished
[[nodiscard]]
inline error_t stream_synchronize(stream_t stream)
{   return N4S_GPU_API(StreamSynchronize)(stream);
}

// Returns and resets the last error, e.g. to check a kernel launch
[[nodiscard]]
inline error_t get_last_error()
{   return N4S_GPU_API(GetLastError)();
}

[[nodiscard]]
inline const char* error_str(error_t err)
{   return N4S_GPU_API(GetErrorString)(err);
}

inline void check(error_t err, const char* msg)
{   if (err != success)
        throw std::runtime_error(std::string(msg) + ": " + error_str(err));
}

} // namespace n4s::gpu

#undef N4S_GPU_API

#endif // N4S_GPU_ENABLED

#endif // N4S_GPU_RUNTIME_HPP
