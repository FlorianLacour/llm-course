package dev.florian.llm.adapter.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.adapter.math.RowWiseSoftmax
import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.attention.SelfAttention
import org.ejml.simple.SimpleMatrix

class ScaledDotProductAttention(
    private val softmax: RowWiseSoftmax = RowWiseSoftmax()
) : SelfAttention {
    override fun compute(qkv: QkvProjectionResult): AttentionResult {
        val query: SimpleMatrix = qkv.queries
        val key: SimpleMatrix = qkv.keys
        val value: SimpleMatrix = qkv.values

        require(query.numRows == key.numRows && key.numRows == value.numRows) {
            "Self-attention requires the same number of query, key and value rows"
        }
        require(query.numCols == key.numCols) {
            "Queries and keys must have the same dimension"
        }
        require(query.numCols > 0) { "Query and key dimension must be positive" }

        val scaledScores: SimpleMatrix = query.mult(key.transpose()).scale(1.0 / Math.sqrt(query.numCols.toDouble()))
        val weights: SimpleMatrix = softmax.compute(scaledScores)
        val result: SimpleMatrix = weights.mult(value)
        return AttentionResult(
            scaledScores = scaledScores,
            weights = weights,
            output = result
        )
    }
}
