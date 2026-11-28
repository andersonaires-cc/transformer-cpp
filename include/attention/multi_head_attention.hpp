
#ifndef TRANSFORMER_MULTI_HEAD_ATTENTION_HPP
#define TRANSFORMER_MULTI_HEAD_ATTENTION_HPP

#include "core/matrix.hpp"
#include "operations/linear.hpp"

#include <cstddef>
#include <vector>

struct MultiHeadAttentionResult {
    Matrix output;
    std::vector<Matrix> attentionWeights;
};

class MultiHeadAttention {
public:
    MultiHeadAttention(
        std::size_t modelDimension,
        std::size_t numberOfHeads
    );

    MultiHeadAttentionResult forward(
        const Matrix& input
    ) const;

private:
    std::vector<Linear> queryProjections_;
    std::vector<Linear> keyProjections_;
    std::vector<Linear> valueProjections_;

    Linear outputProjection_;

    std::size_t modelDimension_;
    std::size_t numberOfHeads_;
    std::size_t headDimension_;
};

#endif
