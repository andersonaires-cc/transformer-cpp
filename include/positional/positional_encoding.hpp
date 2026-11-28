#ifndef POSITIONAL_ENCONDING_HPP
#define POSITIONAL_ENCONDING_HPP

#include "core/matrix.hpp"

#include <cstddef>

class PositionalEncoding
{
private:
    Matrix encoding_;
    
    std::size_t maxSequenceLength_;
    std::size_t modelDimension_;
    void initialize();


public:
    PositionalEncoding(
        std::size_t maxSequenceLengh,
        std::size_t modelDimension
    );
    Matrix forward(std::size_t sequenceLength) const;

    const Matrix& values() const;
};



#endif