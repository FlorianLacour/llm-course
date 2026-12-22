package dev.florian.llm.model.feedforward

import org.ejml.simple.SimpleMatrix

/** Derivatives for Y = ReLU(X W1 + b1) W2 + b2; these do not update parameters. */
data class FeedForwardGradients(
    // dX, passed to the preceding operation; same shape as X.
    val inputGradient: SimpleMatrix,
    // dW1, same shape as the input-to-hidden weights.
    val inputWeightGradient: SimpleMatrix,
    // db1, one row shared across all tokens.
    val inputBiasGradient: SimpleMatrix,
    // dW2, same shape as the hidden-to-output weights.
    val outputWeightGradient: SimpleMatrix,
    // db2, one row shared across all tokens.
    val outputBiasGradient: SimpleMatrix
)
