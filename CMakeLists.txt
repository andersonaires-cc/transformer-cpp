
cmake_minimum_required(VERSION 3.20)

project(transformer_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(transformer
    src/main.cpp
    src/core/matrix.cpp
    src/operations/activations.cpp
    src/operations/linear.cpp
    src/operations/normalization.cpp
    src/embedding/embedding.cpp
    src/positional/positional_encoding.cpp
    src/attention/scaled_dot_product.cpp
    src/attention/self_attention.cpp
    src/attention/multi_head_attention.cpp
    src/operations/dropout.cpp
    src/operations/residual_connection.cpp
    src/operations/feed_forward.cpp
    src/transformer/encoder/transformer_encoder.cpp
    src/transformer/masks/attention_mask.cpp
    src/transformer/decoder/transformer_decoder.cpp
    src/transformer/output/output_projection.cpp
    src/embedding/embedding.cpp
    src/positional/positional_encoding.cpp
    src/transformer/encoder/transformer_encoder.cpp
    src/transformer/transformer.cpp

)

target_include_directories(transformer
    PRIVATE
    include
)
