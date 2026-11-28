
#include "attention/multi_head_attention.hpp"
#include "attention/scaled_dot_product.hpp"

#include <stdexcept>

MultiHeadAttention::MultiHeadAttention(
    std::size_t modelDimension,
    std::size_t numberOfHeads
)
    : outputProjection_(modelDimension, modelDimension),
      modelDimension_(modelDimension),
      numberOfHeads_(numberOfHeads),
      headDimension_(0) {

    if (modelDimension == 0 || numberOfHeads == 0) {
        throw std::invalid_argument(
            "As dimensoes devem ser maiores que zero."
        );
    }

    if (modelDimension % numberOfHeads != 0) {
        throw std::invalid_argument(
            "modelDimension deve ser divisivel por numberOfHeads."
        );
    }

    headDimension_ = modelDimension / numberOfHeads;

    for (std::size_t i = 0; i < numberOfHeads_; ++i) {
        queryProjections_.emplace_back(
            modelDimension_, headDimension_
        );

        keyProjections_.emplace_back(
            modelDimension_, headDimension_
        );

        valueProjections_.emplace_back(
            modelDimension_, headDimension_
        );
    }
}

MultiHeadAttentionResult MultiHeadAttention::forward(
    const Matrix& input,
    const Matrix* mask
) const {
    return forward(input, input, input, mask);
}

MultiHeadAttentionResult MultiHeadAttention::forward(
    const Matrix& query,
    const Matrix& key,
    const Matrix& value,
    const Matrix* mask
) const {

    if (query.cols() != modelDimension_ ||
        key.cols() != modelDimension_ ||
        value.cols() != modelDimension_) {

        throw std::invalid_argument(
            "Q, K e V devem possuir modelDimension features."
        );
    }

    if (key.rows() != value.rows()) {
        throw std::invalid_argument(
            "K e V devem possuir a mesma quantidade de posicoes."
        );
    }

    if (query.rows() == 0 || key.rows() == 0) {
        throw std::invalid_argument(
            "As sequencias de atencao nao podem ser vazias."
        );
    }

    Matrix concatenated(query.rows(), modelDimension_);

    std::vector<Matrix> allAttentionWeights;
    allAttentionWeights.reserve(numberOfHeads_);

    for (std::size_t h = 0; h < numberOfHeads_; ++h) {

        Matrix Q = queryProjections_[h].forward(query);
        Matrix K = keyProjections_[h].forward(key);
        Matrix V = valueProjections_[h].forward(value);

        AttentionResult attention =
            ScaledDotProductAttention::forward(
                Q, K, V, mask
            );

        allAttentionWeights.push_back(attention.weights);

        const std::size_t offset = h * headDimension_;

        for (std::size_t i = 0; i < query.rows(); ++i) {
            for (std::size_t j = 0; j < headDimension_; ++j) {
                concatenated(i, offset + j) =
                    attention.output(i, j);
            }
        }
    }

    Matrix output = outputProjection_.forward(concatenated);

    return {output, allAttentionWeights};
}
