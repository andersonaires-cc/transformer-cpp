
#ifndef TRANSFORMER_OUTPUT_PROJECTION_HPP
#define TRANSFORMER_OUTPUT_PROJECTION_HPP

#include "core/matrix.hpp"
#include "operations/linear.hpp"

#include <cstddef>

struct OutputProjectionResult {
    Matrix logits;
    Matrix probabilities;
};

class OutputProjection {
public:
    OutputProjection(
        std::size_t modelDimension,
        std::size_t vocabularySize
    );

    OutputProjectionResult forward(
        const Matrix& decoderOutput
    ) const;

private:
    Linear projection_;

    std::size_t modelDimension_;
    std::size_t vocabularySize_;
};

#endif
