
#include "transformer/decoder/transformer_decoder.hpp"

#include <stdexcept>

TransformerDecoder::TransformerDecoder(
    std::size_t modelDimension,
    std::size_t numberOfHeads,
    std::size_t feedForwardDimension,
    double dropoutRate
)
    : maskedSelfAttention_(
          modelDimension, numberOfHeads
      ),
      encoderDecoderAttention_(
          modelDimension, numberOfHeads
      ),
      feedForward_(
          modelDimension, feedForwardDimension
      ),
      selfAttentionResidual_(
          modelDimension, dropoutRate
      ),
      crossAttentionResidual_(
          modelDimension, dropoutRate
      ),
      feedForwardResidual_(
          modelDimension, dropoutRate
      ),
      modelDimension_(modelDimension) {

    if (modelDimension == 0) {
        throw std::invalid_argument(
            "modelDimension deve ser maior que zero."
        );
    }
}

Matrix TransformerDecoder::forward(
    const Matrix& input,
    const Matrix& encoderOutput,
    const AttentionMask& targetMask,
    const AttentionMask& memoryMask,
    bool training
) {

    if (input.cols() != modelDimension_ ||
        encoderOutput.cols() != modelDimension_) {

        throw std::invalid_argument(
            "As entradas devem possuir modelDimension features."
        );
    }

    // 1. Masked Self-Attention
    MultiHeadAttentionResult selfAttention =
        maskedSelfAttention_.forward(
            input,
            &targetMask.values()
        );

    Matrix output1 = selfAttentionResidual_.forward(
        input,
        selfAttention.output,
        training
    );

    // 2. Encoder-Decoder Attention
    // Q vem do Decoder.
    // K e V vêm do Encoder.
    MultiHeadAttentionResult crossAttention =
        encoderDecoderAttention_.forward(
            output1,
            encoderOutput,
            encoderOutput,
            &memoryMask.values()
        );

    Matrix output2 = crossAttentionResidual_.forward(
        output1,
        crossAttention.output,
        training
    );

    // 3. Feed Forward Network
    Matrix feedForwardOutput =
        feedForward_.forward(output2);

    Matrix output3 = feedForwardResidual_.forward(
        output2,
        feedForwardOutput,
        training
    );

    return output3;
}
