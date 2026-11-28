
#ifndef TRANSFORMER_ENCODER_HPP
#define TRANSFORMER_ENCODER_HPP

#include "core/matrix.hpp"
#include "attention/multi_head_attention.hpp"
#include "operations/feed_forward.hpp"
#include "operations/residual_connection.hpp"

#include <cstddef>

class TransformerEncoder {
public:
    TransformerEncoder(
        std::size_t modelDimension,
        std::size_t numberOfHeads,
        std::size_t feedForwardDimension,
        double dropoutRate = 0.1
    );

    Matrix forward(
        const Matrix& input,
        bool training = true
    );

private:
    MultiHeadAttention multiHeadAttention_;
    FeedForward feedForward_;

    ResidualConnection attentionResidual_;
    ResidualConnection feedForwardResidual_;

    std::size_t modelDimension_;
};

#endif
