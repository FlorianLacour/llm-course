package dev.florian.llm.model.attention

import org.ejml.simple.SimpleMatrix

data class AttentionResult(
    val scaledScores: SimpleMatrix,
    val weights: SimpleMatrix,
    val output: SimpleMatrix
)
