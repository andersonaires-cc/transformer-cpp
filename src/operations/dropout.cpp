
#include "operations/dropout.hpp"

#include <stdexcept>

Dropout::Dropout(
    double dropoutRate,
    std::uint32_t seed
)
    : dropoutRate_(dropoutRate),
      generator_(seed) {

    if (dropoutRate < 0.0 || dropoutRate >= 1.0) {
        throw std::invalid_argument(
            "A taxa de Dropout deve estar entre 0 e 1."
        );
    }
}

Matrix Dropout::forward(
    const Matrix& input,
    bool training
) {
    if (!training || dropoutRate_ == 0.0) {
        return input;
    }

    Matrix output(input.rows(), input.cols());

    std::bernoulli_distribution distribution(
        1.0 - dropoutRate_
    );

    const double scale = 1.0 / (1.0 - dropoutRate_);

    for (std::size_t i = 0; i < input.rows(); ++i) {
        for (std::size_t j = 0; j < input.cols(); ++j) {
            if (distribution(generator_)) {
                output(i, j) = input(i, j) * scale;
            } else {
                output(i, j) = 0.0;
            }
        }
    }

    return output;
}
