package dev.florian.llm.adapter.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.adapter.math.RowWiseSoftmax
import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.attention.SelfAttention
import org.ejml.simple.SimpleMatrix

class ScaledDotProductAttention(
    private val softmax: RowWiseSoftmax = RowWiseSoftmax()
) : SelfAttention {
    override fun compute(qkv: QkvProjectionResult, mask: SimpleMatrix?): AttentionResult {
        val query: SimpleMatrix = qkv.queries
        val key: SimpleMatrix = qkv.keys
        val value: SimpleMatrix = qkv.values

        require(key.numRows == value.numRows && key.numRows > 0) {
            "Keys and values must have the same positive number of rows"
        }
        require(query.numCols == key.numCols) {
            "Queries and keys must have the same dimension"
        }
        require(query.numCols > 0) { "Query and key dimension must be positive" }
        if (mask != null) {
            require(mask.numRows == query.numRows && mask.numCols == key.numRows) {
                "Mask shape must match query rows and key rows"
            }
            require((0 until mask.numRows).all { row: Int ->
                (0 until mask.numCols).all { column: Int ->
                    mask[row, column] == 0.0 || mask[row, column] == Double.NEGATIVE_INFINITY
                }
            }) { "Mask entries must be zero or negative infinity" }
        }

        val scaledScores: SimpleMatrix = query.mult(key.transpose()).scale(1.0 / Math.sqrt(query.numCols.toDouble()))
        val scores: SimpleMatrix = if (mask == null) scaledScores else scaledScores.plus(mask)
        val weights: SimpleMatrix = softmax.compute(scores)
        val result: SimpleMatrix = weights.mult(value)
        return AttentionResult(
            scaledScores = scaledScores,
            weights = weights,
            output = result
        )
    }

    override fun compute(qkv: QkvProjectionResult): AttentionResult = compute(qkv, null)
}
