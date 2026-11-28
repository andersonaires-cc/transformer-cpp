
#ifndef TRANSFORMER_LINEAR_HPP
#define TRANSFORMER_LINEAR_HPP

#include "core/matrix.hpp"

#include <cstddef>

class Linear {
public:
    Linear(
        std::size_t inputFeatures,
        std::size_t outputFeatures
    );

    Matrix forward(const Matrix& input) const;

    const Matrix& weights() const;
    const Matrix& bias() const;

private:
    Matrix weights_;
    Matrix bias_;

    std::size_t inputFeatures_;
    std::size_t outputFeatures_;

    void initialize();
};

#endif
