
#include "core/matrix.hpp"
#include "operations/feed_forward.hpp"

#include <iostream>

int main() {
    constexpr std::size_t modelDimension = 8;
    constexpr std::size_t feedForwardDimension = 32;

    Matrix input = {
        {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
        {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9},
        {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
        {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1}
    };

    FeedForward feedForward(
        modelDimension,
        feedForwardDimension
    );

    Matrix output = feedForward.forward(input);

    std::cout << "Entrada:\n";
    input.print();

    std::cout << "\nSaida da Feed Forward:\n";
    output.print();

    std::cout << "\nDimensoes da saida: "
              << output.rows() << " x "
              << output.cols() << '\n';

    return 0;
}
