package dev.florian.llm.adapter.projection

import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.projection.CrossAttentionProjection
import org.ejml.simple.SimpleMatrix

class LinearCrossAttentionProjection(
    private val queryWeights: SimpleMatrix,
    private val keyWeights: SimpleMatrix,
    private val valueWeights: SimpleMatrix
) : CrossAttentionProjection {
    override fun project(queryInput: SimpleMatrix, memory: SimpleMatrix): QkvProjectionResult {
        require(queryInput.numCols == queryWeights.numRows) {
            "Decoder input dimension must match query weights rows"
        }
        require(memory.numCols == keyWeights.numRows) {
            "Encoder memory dimension must match key weights rows"
        }
        require(memory.numCols == valueWeights.numRows) {
            "Encoder memory dimension must match value weights rows"
        }
        require(queryWeights.numCols == keyWeights.numCols) {
            "Query and key weights must have the same output dimension"
        }

        val queries: SimpleMatrix = queryInput.mult(queryWeights)
        val keys: SimpleMatrix = memory.mult(keyWeights)
        val values: SimpleMatrix = memory.mult(valueWeights)

        return QkvProjectionResult(
            queries = queries,
            keys = keys,
            values = values
        )
    }
}
