
#ifndef TRANSFORMER_DROPOUT_HPP
#define TRANSFORMER_DROPOUT_HPP

#include "core/matrix.hpp"

#include <cstdint>
#include <random>

class Dropout {
public:
    explicit Dropout(
        double dropoutRate,
        std::uint32_t seed = std::random_device{}()
    );

    Matrix forward(
        const Matrix& input,
        bool training = true
    );

private:
    double dropoutRate_;
    std::mt19937 generator_;
};

#endif
