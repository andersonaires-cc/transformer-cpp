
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
            "As dimensoes do Multi-Head Attention devem ser maiores que zero."
        );
    }

    if (modelDimension % numberOfHeads != 0) {
        throw std::invalid_argument(
            "modelDimension deve ser divisivel por numberOfHeads."
        );
    }

    headDimension_ = modelDimension / numberOfHeads;

    // Criar as projecoes independentes de cada cabeca.
    for (std::size_t i = 0; i < numberOfHeads_; ++i) {

        queryProjections_.emplace_back(
            modelDimension_,
            headDimension_
        );

        keyProjections_.emplace_back(
            modelDimension_,
            headDimension_
        );

        valueProjections_.emplace_back(
            modelDimension_,
            headDimension_
        );
    }
}

MultiHeadAttentionResult MultiHeadAttention::forward(
    const Matrix& input
) const {

    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "A dimensao da entrada e incompatível com modelDimension."
        );
    }

    const std::size_t sequenceLength = input.rows();

    // Matriz que recebera a concatenacao das cabecas.
    Matrix concatenated(
        sequenceLength,
        modelDimension_
    );

    std::vector<Matrix> allAttentionWeights;

    allAttentionWeights.reserve(numberOfHeads_);

    // Executar cada cabeca independentemente.
    for (std::size_t h = 0; h < numberOfHeads_; ++h) {

        // 1. Projetar Query.
        Matrix Q = queryProjections_[h].forward(input);

        // 2. Projetar Key.
        Matrix K = keyProjections_[h].forward(input);

        // 3. Projetar Value.
        Matrix V = valueProjections_[h].forward(input);

        // 4. Calcular Scaled Dot-Product Attention.
        AttentionResult attention =
            ScaledDotProductAttention::forward(Q, K, V);

        // 5. Armazenar os pesos de atencao.
        allAttentionWeights.push_back(attention.weights);

        // 6. Concatenar a saida da cabeca.
        const std::size_t columnOffset = h * headDimension_;

        for (std::size_t i = 0; i < sequenceLength; ++i) {

            for (std::size_t j = 0; j < headDimension_; ++j) {

                concatenated(
                    i,
                    columnOffset + j
                ) = attention.output(i, j);
            }
        }
    }

    // 7. Aplicar a projecao final W^O.
    Matrix output = outputProjection_.forward(concatenated);

    return {
        output,
        allAttentionWeights
    };
}
