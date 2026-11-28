
#ifndef TRANSFORMER_ATTENTION_MASK_HPP
#define TRANSFORMER_ATTENTION_MASK_HPP

#include "core/matrix.hpp"

#include <cstddef>
#include <vector>

class AttentionMask {
public:
    explicit AttentionMask(const Matrix& values);

    static AttentionMask padding(
        std::size_t queryLength,
        const std::vector<bool>& validKeys
    );

    static AttentionMask causal(std::size_t sequenceLength);

    static AttentionMask combine(
        const AttentionMask& first,
        const AttentionMask& second
    );

    const Matrix& values() const;

private:
    Matrix values_;
};

#endif
