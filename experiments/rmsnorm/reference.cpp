#include <cmath>
#include <cstddef>

// Row-major FP32 buffers with independent row strides. The caller owns storage.
extern "C" void rmsnorm_reference(const float* x, const float* weight, float* out,
                                  int rows, int width, int row_stride, double epsilon) {
    for (int row = 0; row < rows; ++row) {
        const auto offset = static_cast<std::size_t>(row) * row_stride;
        const auto target = static_cast<std::size_t>(row) * width;
        double square_sum = 0.0;
        for (int col = 0; col < width; ++col) {
            double value = x[offset + col];
            square_sum += value * value;
        }
        double scale = 1.0 / std::sqrt(square_sum / width + epsilon);
        for (int col = 0; col < width; ++col) {
            out[target + col] = static_cast<float>(x[offset + col] * scale * weight[col]);
        }
    }
}
