
#include "transformer/output/output_projection.hpp"
#include "operations/activations.hpp"

#include <stdexcept>

OutputProjection::OutputProjection(
    std::size_t modelDimension,
    std::size_t vocabularySize
)
    : projection_(modelDimension, vocabularySize),
      modelDimension_(modelDimension),
      vocabularySize_(vocabularySize) {

    if (modelDimension == 0 || vocabularySize == 0) {
        throw std::invalid_argument(
            "As dimensoes da projecao devem ser maiores que zero."
        );
    }
}

OutputProjectionResult OutputProjection::forward(
    const Matrix& decoderOutput
) const {

    if (decoderOutput.cols() != modelDimension_) {
        throw std::invalid_argument(
            "A entrada deve possuir modelDimension features."
        );
    }

    // Transformar representacoes em logits
    Matrix logits = projection_.forward(decoderOutput);

    // Converter logits em probabilidades
    Matrix probabilities = Activations::softmax(logits);

    return {
        logits,
        probabilities
    };
}
