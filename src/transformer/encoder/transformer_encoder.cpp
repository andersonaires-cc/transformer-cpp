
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
            "Dimensao de entrada incompatível."
        );
    }

    MultiHeadAttentionResult attentionResult =
        multiHeadAttention_.forward(input);

    Matrix attentionOutput = attentionResidual_.forward(
        input,
        attentionResult.output,
        training
    );

    Matrix feedForwardOutput =
        feedForward_.forward(attentionOutput);

    return feedForwardResidual_.forward(
        attentionOutput,
        feedForwardOutput,
        training
    );
}

Matrix TransformerEncoder::forward(
    const Matrix& input,
    const AttentionMask& paddingMask,
    bool training
) {
    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "Dimensao de entrada incompatível."
        );
    }

    MultiHeadAttentionResult attentionResult =
        multiHeadAttention_.forward(
            input,
            &paddingMask.values()
        );

    Matrix attentionOutput = attentionResidual_.forward(
        input,
        attentionResult.output,
        training
    );

    Matrix feedForwardOutput =
        feedForward_.forward(attentionOutput);

    return feedForwardResidual_.forward(
        attentionOutput,
        feedForwardOutput,
        training
    );
}
