
#include "core/matrix.hpp"
#include "transformer/output/output_projection.hpp"

#include <iostream>

int main() {
    constexpr std::size_t modelDimension = 8;
    constexpr std::size_t vocabularySize = 10;

    Matrix decoderOutput = {
        {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
        {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9},
        {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
        {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1}
    };

    OutputProjection outputProjection(
        modelDimension,
        vocabularySize
    );

    OutputProjectionResult result =
        outputProjection.forward(decoderOutput);

    std::cout << "Logits:\n";
    result.logits.print();

    std::cout << "\nProbabilidades:\n";
    result.probabilities.print();

    std::cout << "\nDimensoes dos logits: "
              << result.logits.rows() << " x "
              << result.logits.cols() << '\n';

    std::cout << "Dimensoes das probabilidades: "
              << result.probabilities.rows() << " x "
              << result.probabilities.cols() << '\n';

    return 0;
}
