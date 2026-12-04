
#include "transformer/transformer.hpp"

#include <stdexcept>

TransformerEncoderStack::TransformerEncoderStack(
    std::size_t numberOfLayers,
    std::size_t modelDimension,
    std::size_t numberOfHeads,
    std::size_t feedForwardDimension,
    double dropoutRate
)
    : modelDimension_(modelDimension) {

    if (numberOfLayers == 0) {
        throw std::invalid_argument(
            "O Encoder precisa ter pelo menos uma camada."
        );
    }

    if (modelDimension == 0 ||
        numberOfHeads == 0 ||
        feedForwardDimension == 0) {

        throw std::invalid_argument(
            "As dimensoes devem ser maiores que zero."
        );
    }

    if (modelDimension % numberOfHeads != 0) {
        throw std::invalid_argument(
            "modelDimension deve ser divisivel por numberOfHeads."
        );
    }

    if (dropoutRate < 0.0 || dropoutRate >= 1.0) {
        throw std::invalid_argument(
            "dropoutRate deve estar entre 0 e 1."
        );
    }

    layers_.reserve(numberOfLayers);

    for (std::size_t i = 0; i < numberOfLayers; ++i) {

        layers_.emplace_back(
            modelDimension,
            numberOfHeads,
            feedForwardDimension,
            dropoutRate
        );
    }
}

Matrix TransformerEncoderStack::forward(
    const Matrix& input,
    bool training
) {

    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "Dimensao da entrada incompatível com d_model."
        );
    }

    Matrix output = input;

    for (auto& layer : layers_) {
        output = layer.forward(output, training);
    }

    return output;
}

Matrix TransformerEncoderStack::forward(
    const Matrix& input,
    const AttentionMask& paddingMask,
    bool training
) {

    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "Dimensao da entrada incompatível com d_model."
        );
    }

    Matrix output = input;

    for (auto& layer : layers_) {
        output = layer.forward(
            output,
            paddingMask,
            training
        );
    }

    return output;
}

std::size_t TransformerEncoderStack::numberOfLayers() const {
    return layers_.size();
}
