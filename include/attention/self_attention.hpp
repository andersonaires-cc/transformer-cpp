#ifndef TRANSFORMER_SELF_ATTENTION_HPP
#define TRANSFORMER_SELF_ATTENTION_HPP

#include "core/matrix.hpp"
#include "operations/linear.hpp"
#include "attention/scaled_dot_product.hpp"

#include <cstddef>

class SelfAttention
{
private:
    Linear queryProjection_;
    Linear keyProjection_;
    Linear valueProjection_;

    std::size_t modelDimension_;
public:
    explicit SelfAttention(std::size_t modelDimension);
    AttentionResult forward(const Matrix& input) const;
    
};




#endif