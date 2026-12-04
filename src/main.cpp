
#include "embedding/embedding.hpp"
#include "positional/positional_encoding.hpp"
#include "transformer/transformer.hpp"

#include <iostream>
#include <vector>

int main() {

    // 1. Vocabulário
    Vocabulary vocabulary;

    vocabulary.addToken("eu");
    vocabulary.addToken("gosto");
    vocabulary.addToken("de");
    vocabulary.addToken("cafe");

    // 2. Configurações
    const std::size_t modelDimension = 8;
    const std::size_t numberOfHeads = 2;
    const std::size_t feedForwardDimension = 32;
    const std::size_t numberOfLayers = 6;

    // 3. Codificação dos tokens
    std::vector<std::size_t> tokens =
        vocabulary.encode({
            "eu", "gosto", "de", "cafe"
        });

    // 4. Input Embedding
    InputEmbedding embedding(
        vocabulary.size(),
        modelDimension
    );

    Matrix embeddings = embedding.forward(tokens);

    // 5. Positional Encoding
    PositionalEncoding positionalEncoding(
        100,
        modelDimension
    );

    Matrix positions = positionalEncoding.forward(
        embeddings.rows()
    );

    Matrix input = embeddings + positions;

    // 6. Transformer Encoder com seis camadas
    TransformerEncoderStack encoder(
        numberOfLayers,
        modelDimension,
        numberOfHeads,
        feedForwardDimension
    );
    // 7. Forward
    Matrix output = encoder.forward(input);

    // 8. Resultados
    std::cout << "Quantidade de camadas: "
              << encoder.numberOfLayers()
              << '\n';

    std::cout << "\nEntrada do Transformer:\n";
    input.print();

    std::cout << "\nSaida do Transformer Encoder:\n";
    output.print();

    std::cout << "\nDimensoes da saida: "
              << output.rows()
              << " x "
              << output.cols()
              << '\n';

    return 0;
}
