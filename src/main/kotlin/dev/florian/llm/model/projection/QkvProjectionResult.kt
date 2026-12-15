package dev.florian.llm.model.projection

import org.ejml.simple.SimpleMatrix

data class QkvProjectionResult(
    val queries: SimpleMatrix,
    val keys: SimpleMatrix,
    val values: SimpleMatrix
)
