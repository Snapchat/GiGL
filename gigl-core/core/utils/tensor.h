#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace gigl {

// Wraps a vector's heap buffer as a 1-D tensor of the same element type without copying.
// The tensor owns the vector, including its spare capacity, and its storage cannot be resized to a larger size.
template<typename T>
torch::Tensor tensorFromVector(std::vector<T>&& values) {
    auto* const owner = new std::vector<T>(std::move(values));
    return torch::from_blob(
        owner->data(),
        {static_cast<int64_t>(owner->size())},
        [owner](void*) { delete owner; },
        torch::TensorOptions().dtype(c10::CppTypeToScalarType<T>::value));
}

} // namespace gigl
