#include <torch/torch.h>

#include <gtest/gtest.h>
#include "utils/tensor.h"

#include <cstdint>
#include <utility>
#include <vector>

using gigl::tensorFromVector;

namespace {

template<typename T>
void expectTensorOfType(std::vector<T> values, torch::ScalarType expectedDtype) {
    const std::vector<T> expectedValues = values;

    const torch::Tensor tensor = tensorFromVector(std::move(values));

    EXPECT_EQ(tensor.scalar_type(), expectedDtype);
    ASSERT_EQ(tensor.numel(), static_cast<int64_t>(expectedValues.size()));
    for (size_t i = 0; i < expectedValues.size(); ++i) {
        EXPECT_EQ(tensor[static_cast<int64_t>(i)].template item<T>(), expectedValues[i]);
    }
}

} // namespace

TEST(TensorFromVector, TakesOverTheBufferWithoutCopying) {
    std::vector<int64_t> values{7, -3, 11};
    const int64_t* const buffer = values.data();

    const torch::Tensor tensor = tensorFromVector(std::move(values));

    EXPECT_EQ(tensor.data_ptr<int64_t>(), buffer);
    EXPECT_EQ(tensor.sizes(), (std::vector<int64_t>{3}));
    EXPECT_EQ(tensor.scalar_type(), torch::kLong);
    EXPECT_TRUE(torch::equal(tensor, torch::tensor(std::vector<int64_t>{7, -3, 11}, torch::kLong)));
}

TEST(TensorFromVector, KeepsTheElementType) {
    expectTensorOfType<double>({0.5, -1.25}, torch::kDouble);
    expectTensorOfType<float>({1.5F, -2.0F}, torch::kFloat);
    expectTensorOfType<int32_t>({4, -5}, torch::kInt);
    expectTensorOfType<uint8_t>({0, 255}, torch::kUInt8);
}

TEST(TensorFromVector, EmptyVectorGivesAnEmptyTensor) {
    const torch::Tensor tensor = tensorFromVector(std::vector<double>{});

    EXPECT_EQ(tensor.sizes(), (std::vector<int64_t>{0}));
    EXPECT_EQ(tensor.scalar_type(), torch::kDouble);
    EXPECT_EQ(tensor.reshape({0, 8}).sizes(), (std::vector<int64_t>{0, 8}));
}

TEST(TensorFromVector, ViewKeepsTheBufferAlive) {
    torch::Tensor view;
    {
        const torch::Tensor base = tensorFromVector(std::vector<int64_t>{1, 2, 3, 4, 5, 6});
        view = base.reshape({3, 2});
    }

    EXPECT_TRUE(
        torch::equal(view, torch::tensor(std::vector<int64_t>{1, 2, 3, 4, 5, 6}, torch::kLong).reshape({3, 2})));
}
