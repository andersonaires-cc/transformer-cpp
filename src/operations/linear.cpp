
#include "operations/linear.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

Linear::Linear(
    std::size_t inputFeatures,
    std::size_t outputFeatures
)
    : weights_(inputFeatures, outputFeatures),
      bias_(1, outputFeatures),
      inputFeatures_(inputFeatures),
      outputFeatures_(outputFeatures) {

    if (inputFeatures == 0 || outputFeatures == 0) {
        throw std::invalid_argument(
            "As dimensoes da camada Linear devem ser maiores que zero."
        );
    }

    initialize();
}

void Linear::initialize() {

    // Inicializacao Xavier/Glorot uniforme.
    const double limit = std::sqrt(
        6.0 / static_cast<double>(
            inputFeatures_ + outputFeatures_
        )
    );

    std::random_device rd;
    std::mt19937 generator(rd());

    std::uniform_real_distribution<double> distribution(
        -limit,
        limit
    );

    for (std::size_t i = 0; i < inputFeatures_; ++i) {
        for (std::size_t j = 0; j < outputFeatures_; ++j) {
            weights_(i, j) = distribution(generator);
        }
    }

    // Bias inicializado com zero.
    for (std::size_t j = 0; j < outputFeatures_; ++j) {
        bias_(0, j) = 0.0;
    }
}

Matrix Linear::forward(const Matrix& input) const {

    if (input.cols() != inputFeatures_) {
        throw std::invalid_argument(
            "A quantidade de features da entrada "
            "nao corresponde a camada Linear."
        );
    }

    Matrix output = input.matmul(weights_);

    // Adiciona o bias em todas as linhas.
    for (std::size_t i = 0; i < output.rows(); ++i) {
        for (std::size_t j = 0; j < outputFeatures_; ++j) {
            output(i, j) += bias_(0, j);
        }
    }

    return output;
}

const Matrix& Linear::weights() const {
    return weights_;
}

const Matrix& Linear::bias() const {
    return bias_;
}
