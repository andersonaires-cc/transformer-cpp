
#ifndef TRANSFORMER_DECODER_HPP
#define TRANSFORMER_DECODER_HPP

#include "core/matrix.hpp"
#include "attention/multi_head_attention.hpp"
#include "operations/feed_forward.hpp"
#include "operations/residual_connection.hpp"
#include "transformer/masks/attention_mask.hpp"

#include <cstddef>

class TransformerDecoder {
public:
    TransformerDecoder(
        std::size_t modelDimension,
        std::size_t numberOfHeads,
        std::size_t feedForwardDimension,
        double dropoutRate = 0.1
    );

    Matrix forward(
        const Matrix& input,
        const Matrix& encoderOutput,
        const AttentionMask& targetMask,
        const AttentionMask& memoryMask,
        bool training = true
    );

private:
    MultiHeadAttention maskedSelfAttention_;
    MultiHeadAttention encoderDecoderAttention_;

    FeedForward feedForward_;

    ResidualConnection selfAttentionResidual_;
    ResidualConnection crossAttentionResidual_;
    ResidualConnection feedForwardResidual_;

    std::size_t modelDimension_;
};

#endif
