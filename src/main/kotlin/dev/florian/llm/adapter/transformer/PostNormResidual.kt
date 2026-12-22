package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.regularization.Dropout
import org.ejml.simple.SimpleMatrix

class PostNormResidual(
    private val normalization: LayerNorm,
    private val dropout: Dropout
) {
    fun addAndNorm(input: SimpleMatrix, transformed: SimpleMatrix, training: Boolean): SimpleMatrix {
        require(input.numRows == transformed.numRows && input.numCols == transformed.numCols) {
            "Residual input and transformed output must have the same shape"
        }
        val contribution: SimpleMatrix = dropout.apply(transformed, training)
        return normalization.normalize(input.plus(contribution))
    }
}
