
#include "operations/feed_forward.hpp"
#include "operations/activations.hpp"

#include <stdexcept>

FeedForward::FeedForward(
    std::size_t modelDimension,
    std::size_t feedForwardDimension
)
    : linear1_(modelDimension, feedForwardDimension),
      linear2_(feedForwardDimension, modelDimension),
      modelDimension_(modelDimension),
      feedForwardDimension_(feedForwardDimension) {

    if (modelDimension == 0 || feedForwardDimension == 0) {
        throw std::invalid_argument(
            "As dimensoes da Feed Forward devem ser maiores que zero."
        );
    }
}

Matrix FeedForward::forward(const Matrix& input) const {
    if (input.cols() != modelDimension_) {
        throw std::invalid_argument(
            "A dimensao da entrada é incompatível com modelDimension."
        );
    }

    // Primeira transformação linear: d_model -> d_ff
    Matrix hidden = linear1_.forward(input);

    // Aplicação da função de ativação ReLU
    hidden = Activations::relu(hidden);

    // Segunda transformação linear: d_ff -> d_model
    Matrix output = linear2_.forward(hidden);

    return output;
}
