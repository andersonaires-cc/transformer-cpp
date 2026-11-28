
#ifndef TRANSFORMER_FEED_FORWARD_HPP
#define TRANSFORMER_FEED_FORWARD_HPP

#include "core/matrix.hpp"
#include "operations/linear.hpp"

#include <cstddef>

class FeedForward {
public:
    FeedForward(
        std::size_t modelDimension,
        std::size_t feedForwardDimension
    );

    Matrix forward(const Matrix& input) const;

private:
    Linear linear1_;
    Linear linear2_;

    std::size_t modelDimension_;
    std::size_t feedForwardDimension_;
};

#endif
