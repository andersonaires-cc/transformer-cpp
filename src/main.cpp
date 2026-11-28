
#include "attention/multi_head_attention.hpp"

#include <iostream>

int main() {

    // Quatro tokens, oito dimensoes.
    Matrix X = {
        {1.0, 0.0, 0.0, 1.0, 0.5, 0.2, 0.1, 0.3},
        {0.0, 1.0, 0.0, 1.0, 0.2, 0.4, 0.6, 0.1},
        {1.0, 1.0, 0.0, 0.0, 0.3, 0.5, 0.2, 0.7},
        {0.0, 0.0, 1.0, 1.0, 0.6, 0.1, 0.4, 0.2}
    };

    const std::size_t modelDimension = 8;
    const std::size_t numberOfHeads = 2;

    // Criar Multi-Head Attention.
    MultiHeadAttention multiHeadAttention(
        modelDimension,
        numberOfHeads
    );

    // Executar.
    MultiHeadAttentionResult result =
        multiHeadAttention.forward(X);

    std::cout << "Entrada X:\n";
    X.print();

    std::cout << "\nQuantidade de cabecas: "
              << result.attentionWeights.size()
              << "\n";

    // Exibir os pesos de cada cabeca.
    for (std::size_t h = 0;
         h < result.attentionWeights.size();
         ++h) {

        std::cout << "\nPesos de atencao - Cabeca "
                  << h + 1 << ":\n";

        result.attentionWeights[h].print();
    }

    std::cout << "\nSaida do Multi-Head Attention:\n";
    result.output.print();

    std::cout << "\nDimensoes da saida: "
              << result.output.rows()
              << " x "
              << result.output.cols()
              << "\n";

    return 0;
}
