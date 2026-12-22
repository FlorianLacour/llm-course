package dev.florian.llm.model.projection

import org.ejml.simple.SimpleMatrix

/**
 * Gradients for Y = XW + b, where b is shared across rows and G = dL/dY.
 * These are derivatives, not updated parameter values; parameter updates happen separately.
 */
data class LinearProjectionGradients(
    // dL/dX = G W^T: same shape as X, passed to the preceding layer.
    val inputGradient: SimpleMatrix,
    // dL/dW = X^T G: same shape as W, sums contributions from all input rows.
    val weightGradient: SimpleMatrix,
    // dL/db = sum of G's rows: one row, since every output row uses the same bias.
    val biasGradient: SimpleMatrix
)
