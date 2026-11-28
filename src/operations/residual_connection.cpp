
#include "operations/residual_connection.hpp"

#include <stdexcept>

ResidualConnection::ResidualConnection(
    std::size_t modelDimension,
    double dropoutRate
)
    : dropout_(dropoutRate),
      layerNorm_(modelDimension) {
}

Matrix ResidualConnection::forward(
    const Matrix& input,
    const Matrix& sublayerOutput,
    bool training
) {
    if (input.rows() != sublayerOutput.rows() ||
        input.cols() != sublayerOutput.cols()) {

        throw std::invalid_argument(
            "As dimensoes das matrizes devem ser iguais."
        );
    }

    Matrix dropped = dropout_.forward(
        sublayerOutput,
        training
    );

    Matrix residual = input + dropped;

    return layerNorm_.forward(residual);
}
