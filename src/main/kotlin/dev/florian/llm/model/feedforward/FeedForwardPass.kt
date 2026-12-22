package dev.florian.llm.model.feedforward

import org.ejml.simple.SimpleMatrix

/** Treat these matrices as read-only until backward; weights must also remain unchanged. */
data class FeedForwardPass(
    val input: SimpleMatrix,
    // Z = X W1 + b1, used to recover the ReLU derivative from the forward pass.
    val preActivation: SimpleMatrix,
    // H = ReLU(Z), needed for the output weight gradient.
    val activated: SimpleMatrix,
    val output: SimpleMatrix
)
