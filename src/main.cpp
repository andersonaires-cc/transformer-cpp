
#include "embedding/embedding.hpp"
#include "positional/positional_encoding.hpp"

#include <iostream>
#include <vector>
#include <string>

int main() {

    // 1. Criar vocabulario
    Vocabulary vocabulary;

    vocabulary.addToken("eu");
    vocabulary.addToken("gosto");
    vocabulary.addToken("de");
    vocabulary.addToken("cafe");

    // 2. Criar sequencia
    std::vector<std::string> sentence = {
        "eu",
        "gosto",
        "de",
        "cafe"
    };

    // 3. Converter tokens em indices
    std::vector<std::size_t> indices =
        vocabulary.encode(sentence);

    // 4. Configurar dimensoes
    const std::size_t modelDimension = 4;
    const std::size_t maxSequenceLength = 100;

    // 5. Criar Input Embedding
    InputEmbedding embedding(
        vocabulary.size(),
        modelDimension
    );

    Matrix embeddings = embedding.forward(indices);

    // 6. Criar Positional Encoding
    PositionalEncoding positionalEncoding(
        maxSequenceLength,
        modelDimension
    );

    Matrix positions = positionalEncoding.forward(
        sentence.size()
    );

    // 7. Somar embeddings e posicoes
    Matrix input = embeddings + positions;

    // 8. Exibir resultados
    std::cout << "Input Embedding:\n";
    embeddings.print();

    std::cout << "\nPositional Encoding:\n";
    positions.print();

    std::cout << "\nEntrada final do Transformer:\n";
    input.print();

    std::cout << "\nDimensoes da entrada: "
              << input.rows()
              << " x "
              << input.cols()
              << "\n";

    return 0;
}
