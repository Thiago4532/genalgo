#ifndef GENALGO_CUDA_DEVICE_BUFFER_CUH
#define GENALGO_CUDA_DEVICE_BUFFER_CUH

#include "base.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <string>

GA_NAMESPACE_BEGIN

inline void cudaCheck(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

#define CUDA_CHECK(expr) cudaCheck(expr, #expr)

template <typename T>
class DeviceBuffer {
    struct Deleter {
        void operator()(T* ptr) const { cudaFree(ptr); }
    };

public:
    void reserve(std::size_t count) {
        if (count <= capacity)
            return;
        auto next = std::max(count, capacity + capacity / 2);
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, next * sizeof(T)));
        data.reset(ptr);
        capacity = next;
    }

    T* get() const { return data.get(); }

    void upload(T const* host, std::size_t count) {
        if (count > 0)
            CUDA_CHECK(cudaMemcpy(get(), host, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T* host, std::size_t count) const {
        CUDA_CHECK(cudaMemcpy(host, get(), count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void retain(T const* device, std::size_t count) {
        reserve(count);
        if (count)
            CUDA_CHECK(cudaMemcpyAsync(get(), device, count * sizeof(T), cudaMemcpyDeviceToDevice));
    }

private:
    std::unique_ptr<T, Deleter> data;
    std::size_t capacity = 0;
};

GA_NAMESPACE_END

#endif
