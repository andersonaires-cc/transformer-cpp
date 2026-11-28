
#include "positional/positional_encoding.hpp"

#include <cmath>
#include <stdexcept>

PositionalEncoding::PositionalEncoding(
    std::size_t maxSequenceLength,
    std::size_t modelDimension
)
    : encoding_(maxSequenceLength, modelDimension),
      maxSequenceLength_(maxSequenceLength),
      modelDimension_(modelDimension) {

    if (maxSequenceLength == 0 || modelDimension == 0) {
        throw std::invalid_argument(
            "As dimensoes do Positional Encoding devem ser maiores que zero."
        );
    }

    initialize();
}

void PositionalEncoding::initialize() {

    for (std::size_t pos = 0; pos < maxSequenceLength_; ++pos) {

        for (std::size_t i = 0; i < modelDimension_; ++i) {

            // Calcula 2i / d_model
            const double exponent =
                static_cast<double>(2 * (i / 2)) /
                static_cast<double>(modelDimension_);

            // Calcula o denominador: 10000^(2i/d_model)
            const double denominator = std::pow(
                10000.0,
                exponent
            );

            // Argumento das funcoes seno e cosseno
            const double angle =
                static_cast<double>(pos) / denominator;

            // Dimensoes pares: seno
            if (i % 2 == 0) {
                encoding_(pos, i) = std::sin(angle);
            }
            // Dimensoes impares: cosseno
            else {
                encoding_(pos, i) = std::cos(angle);
            }
        }
    }
}

Matrix PositionalEncoding::forward(
    std::size_t sequenceLength
) const {

    if (sequenceLength > maxSequenceLength_) {
        throw std::out_of_range(
            "Sequencia maior que o limite do Positional Encoding."
        );
    }

    Matrix output(sequenceLength, modelDimension_);

    for (std::size_t i = 0; i < sequenceLength; ++i) {
        for (std::size_t j = 0; j < modelDimension_; ++j) {
            output(i, j) = encoding_(i, j);
        }
    }

    return output;
}

const Matrix& PositionalEncoding::values() const {
    return encoding_;
}
