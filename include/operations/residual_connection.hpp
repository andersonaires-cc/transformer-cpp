
#ifndef TRANSFORMER_RESIDUAL_CONNECTION_HPP
#define TRANSFORMER_RESIDUAL_CONNECTION_HPP

#include "core/matrix.hpp"
#include "operations/dropout.hpp"
#include "operations/normalization.hpp"

class ResidualConnection {
public:
    ResidualConnection(
        std::size_t modelDimension,
        double dropoutRate = 0.1
    );

    Matrix forward(
        const Matrix& input,
        const Matrix& sublayerOutput,
        bool training = true
    );

private:
    Dropout dropout_;
    LayerNorm layerNorm_;
};

#endif
