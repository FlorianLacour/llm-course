package dev.florian.llm.adapter.projection

import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.projection.QkvProjection
import org.ejml.simple.SimpleMatrix

class LinearQkvProjection(
    private val queryWeights: SimpleMatrix,
    private val keyWeights: SimpleMatrix,
    private val valueWeights: SimpleMatrix
) : QkvProjection {
    override fun project(input: SimpleMatrix): QkvProjectionResult {
        require(input.numCols() == queryWeights.getNumRows()) {
            "Input dimension must match query weights dimension"
        }
        require(input.numCols() == keyWeights.getNumRows()) {
            "Input dimension must match key weights dimension"
        }
        require(input.numCols() == valueWeights.getNumRows()) {
            "Input dimension must match value weights dimension"
        }
        require(queryWeights.numCols == keyWeights.numCols) {
            "Query and key weights must have the same output dimension"
        }
        val query: SimpleMatrix = input.mult(queryWeights)
        val key: SimpleMatrix = input.mult(keyWeights)
        val value: SimpleMatrix = input.mult(valueWeights)
        return QkvProjectionResult(query, key, value)
    }
}
