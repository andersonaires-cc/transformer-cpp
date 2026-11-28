
#include "transformer/masks/attention_mask.hpp"

#include <stdexcept>

AttentionMask::AttentionMask(const Matrix& values)
    : values_(values) {

    for (std::size_t i = 0; i < values_.rows(); ++i) {
        for (std::size_t j = 0; j < values_.cols(); ++j) {
            if (values_(i, j) != 0.0 && values_(i, j) != 1.0) {
                throw std::invalid_argument(
                    "A mascara deve conter apenas 0 ou 1."
                );
            }
        }
    }
}

AttentionMask AttentionMask::padding(
    std::size_t queryLength,
    const std::vector<bool>& validKeys
) {
    if (queryLength == 0 || validKeys.empty()) {
        throw std::invalid_argument(
            "A mascara de padding nao pode ser vazia."
        );
    }

    Matrix mask(queryLength, validKeys.size());

    for (std::size_t i = 0; i < queryLength; ++i) {
        for (std::size_t j = 0; j < validKeys.size(); ++j) {
            mask(i, j) = validKeys[j] ? 1.0 : 0.0;
        }
    }

    return AttentionMask(mask);
}

AttentionMask AttentionMask::causal(
    std::size_t sequenceLength
) {
    if (sequenceLength == 0) {
        throw std::invalid_argument(
            "O comprimento da sequencia deve ser maior que zero."
        );
    }

    Matrix mask(sequenceLength, sequenceLength);

    for (std::size_t i = 0; i < sequenceLength; ++i) {
        for (std::size_t j = 0; j < sequenceLength; ++j) {
            mask(i, j) = (j <= i) ? 1.0 : 0.0;
        }
    }

    return AttentionMask(mask);
}

AttentionMask AttentionMask::combine(
    const AttentionMask& first,
    const AttentionMask& second
) {
    if (first.values_.rows() != second.values_.rows() ||
        first.values_.cols() != second.values_.cols()) {

        throw std::invalid_argument(
            "As mascaras devem possuir as mesmas dimensoes."
        );
    }

    Matrix combined = first.values_.hadamard(second.values_);

    return AttentionMask(combined);
}

const Matrix& AttentionMask::values() const {
    return values_;
}
