
#include "core/matrix.hpp"
#include "transformer/encoder/transformer_encoder.hpp"

#include <iostream>

int main() {
    constexpr std::size_t modelDimension = 8;
    constexpr std::size_t numberOfHeads = 2;
    constexpr std::size_t feedForwardDimension = 32;

    Matrix input = {
        {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
        {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9},
        {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
        {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1}
    };

    TransformerEncoder encoder(
        modelDimension,
        numberOfHeads,
        feedForwardDimension,
        0.1
    );

    // training = false: desativa o Dropout para inferência
    Matrix output = encoder.forward(input, false);

    std::cout << "Entrada do Encoder:\n";
    input.print();

    std::cout << "\nSaida do Encoder:\n";
    output.print();

    std::cout << "\nDimensoes da saida: "
              << output.rows() << " x "
              << output.cols() << '\n';

    return 0;
}
