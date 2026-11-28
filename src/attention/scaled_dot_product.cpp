
#include "attention/scaled_dot_product.hpp"
#include "operations/activations.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

AttentionResult ScaledDotProductAttention::forward(
    const Matrix& Q,
    const Matrix& K,
    const Matrix& V,
    const Matrix* mask
) {
    if (Q.cols() != K.cols()) {
        throw std::invalid_argument(
            "Q e K devem possuir a mesma dimensao de features."
        );
    }

    if (K.rows() != V.rows()) {
        throw std::invalid_argument(
            "K e V devem possuir a mesma quantidade de posicoes."
        );
    }

    if (Q.rows() == 0 || K.rows() == 0 || K.cols() == 0) {
        throw std::invalid_argument(
            "As entradas da atencao nao podem ser vazias."
        );
    }

    Matrix scores = Q.matmul(K.transpose());

    scores = scores * (1.0 / std::sqrt(
        static_cast<double>(K.cols())
    ));

    if (mask != nullptr) {
        if (mask->rows() != scores.rows() ||
            mask->cols() != scores.cols()) {

            throw std::invalid_argument(
                "Dimensoes da mascara incompatíveis com os scores."
            );
        }

        for (std::size_t i = 0; i < scores.rows(); ++i) {
            bool hasAllowedPosition = false;

            for (std::size_t j = 0; j < scores.cols(); ++j) {
                if ((*mask)(i, j) == 0.0) {
                    scores(i, j) =
                        -std::numeric_limits<double>::infinity();
                } else {
                    hasAllowedPosition = true;
                }
            }

            if (!hasAllowedPosition) {
                throw std::invalid_argument(
                    "Uma linha da mascara bloqueia todas as posicoes."
                );
            }
        }
    }

    Matrix weights = Activations::softmax(scores);
    Matrix output = weights.matmul(V);

    return {output, weights};
}
