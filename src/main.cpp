
#include "attention/self_attention.hpp"

#include <iostream>

int main() {

    // Entrada com quatro tokens e quatro features.
    Matrix X = {
        {1.0, 0.0, 0.0, 1.0},
        {0.0, 1.0, 0.0, 1.0},
        {1.0, 1.0, 0.0, 0.0},
        {0.0, 0.0, 1.0, 1.0}
    };

    const std::size_t modelDimension = 4;

    // Criar Self-Attention.
    SelfAttention selfAttention(modelDimension);

    // Executar mecanismo de atenção.
    AttentionResult result = selfAttention.forward(X);

    std::cout << "Entrada X:\n";
    X.print();

    std::cout << "\nPesos de atencao:\n";
    result.weights.print();

    std::cout << "\nSaida do Self-Attention:\n";
    result.output.print();

    std::cout << "\nDimensoes dos pesos: "
              << result.weights.rows()
              << " x "
              << result.weights.cols()
              << "\n";

    std::cout << "\nDimensoes da saida: "
              << result.output.rows()
              << " x "
              << result.output.cols()
              << "\n";

    return 0;
}
