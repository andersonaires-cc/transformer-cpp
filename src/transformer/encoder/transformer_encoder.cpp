
#include "transformer/encoder/transformer_encoder.hpp"

#include <stdexcept>

TransformerEncoder::TransformerEncoder(
    std::size_t modelDimension,
    std::size_t numberOfHeads,
    std::size_t feedForwardDimension,
    double dropoutRate
)
    : multiHeadAttention_(
          modelDimension,
          numberOfHeads
      ),
      feedForward_(
          modelDimension,
          feedForwardDimension
      ),
      attentionResidual_(
          modelDimension,
          dropoutRate
      ),
      feedForwardResidual_(
          modelDimension,
          dropoutRate
      ),
      modelDimension_(modelDimension) {

    if (modelDimension == 0) {
        throw std::invalid_argument(
            "modelDimension deve ser maior que zero."
        );
    }
}

Matrix TransformerEncoder::forward(
    const Matrix& input,
    bool training
) {
    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "A dimensao da entrada e incompatível com modelDimension."
        );
    }

    // Subcamada 1: Multi-Head Self-Attention
    MultiHeadAttentionResult attentionResult =
        multiHeadAttention_.forward(input);

    // Dropout + conexão residual + LayerNorm
    Matrix attentionOutput = attentionResidual_.forward(
        input,
        attentionResult.output,
        training
    );

    // Subcamada 2: Feed Forward Network
    Matrix feedForwardOutput =
        feedForward_.forward(attentionOutput);

    // Dropout + conexão residual + LayerNorm
    Matrix encoderOutput = feedForwardResidual_.forward(
        attentionOutput,
        feedForwardOutput,
        training
    );

    return encoderOutput;
}
