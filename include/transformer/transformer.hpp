
#ifndef TRANSFORMER_HPP
#define TRANSFORMER_HPP

#include "transformer/encoder/transformer_encoder.hpp"

#include <cstddef>
#include <vector>

class TransformerEncoderStack {
public:
    TransformerEncoderStack(
        std::size_t numberOfLayers,
        std::size_t modelDimension,
        std::size_t numberOfHeads,
        std::size_t feedForwardDimension,
        double dropoutRate = 0.1
    );

    Matrix forward(
        const Matrix& input,
        bool training = true
    );

    Matrix forward(
        const Matrix& input,
        const AttentionMask& paddingMask,
        bool training = true
    );

    std::size_t numberOfLayers() const;

private:
    std::vector<TransformerEncoder> layers_;

    std::size_t modelDimension_;
};

#endif
