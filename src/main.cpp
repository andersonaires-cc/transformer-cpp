
#include "core/matrix.hpp"

#include "transformer/encoder/transformer_encoder.hpp"
#include "transformer/decoder/transformer_decoder.hpp"
#include "transformer/masks/attention_mask.hpp"

#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t dModel = 8;
    constexpr std::size_t heads = 2;
    constexpr std::size_t dFF = 32;

    // Sequencia de origem: 4 tokens validos + 2 PAD
    Matrix source = {
        {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
        {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9},
        {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
        {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
    };

    // Entrada do Decoder: 4 posicoes
    Matrix target = {
        {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8},
        {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9},
        {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
        {0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1}
    };

    std::vector<bool> sourceValid = {
        true, true, true, true, false, false
    };

    std::vector<bool> targetValid = {
        true, true, true, true
    };

    // Encoder: mascara 6 x 6
    AttentionMask sourceMask =
        AttentionMask::padding(6, sourceValid);

    // Decoder: mascara causal 4 x 4
    AttentionMask causalMask =
        AttentionMask::causal(4);

    AttentionMask targetPaddingMask =
        AttentionMask::padding(4, targetValid);

    AttentionMask targetMask =
        AttentionMask::combine(
            causalMask,
            targetPaddingMask
        );

    // Decoder consultando a memoria do Encoder: 4 x 6
    AttentionMask memoryMask =
        AttentionMask::padding(4, sourceValid);

    TransformerEncoder encoder(dModel, heads, dFF, 0.1);

    TransformerDecoder decoder(dModel, heads, dFF, 0.1);

    Matrix encoderOutput = encoder.forward(
        source,
        sourceMask,
        false
    );

    Matrix decoderOutput = decoder.forward(
        target,
        encoderOutput,
        targetMask,
        memoryMask,
        false
    );

    std::cout << "Encoder output:\n";
    encoderOutput.print();

    std::cout << "\nDecoder output:\n";
    decoderOutput.print();

    std::cout << "\nDimensoes do Encoder: "
              << encoderOutput.rows() << " x "
              << encoderOutput.cols() << '\n';

    std::cout << "Dimensoes do Decoder: "
              << decoderOutput.rows() << " x "
              << decoderOutput.cols() << '\n';

    return 0;
}
