#include "attention/self_attention.hpp"


#include <stdexcept>


SelfAttention::SelfAttention(std::size_t modelDimension)
    : queryProjection_(modelDimension, modelDimension),
      keyProjection_(modelDimension, modelDimension),
      valueProjection_(modelDimension, modelDimension),
      modelDimension_(modelDimension) {

    if (modelDimension == 0) {
        throw std::invalid_argument(
            "A dimensao do modelo deve ser maior que zero."
        );
    }
}

AttentionResult SelfAttention::forward(
    const Matrix& input
) const {

    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "A entrada possui dimensao incompatível com o modelo."
        );
    }

    // 1. Gerar Query.
    Matrix Q = queryProjection_.forward(input);

    // 2. Gerar Key.
    Matrix K = keyProjection_.forward(input);

    // 3. Gerar Value.
    Matrix V = valueProjection_.forward(input);

    // 4. Calcular Scaled Dot-Product Attention.
    return ScaledDotProductAttention::forward(Q, K, V);
}