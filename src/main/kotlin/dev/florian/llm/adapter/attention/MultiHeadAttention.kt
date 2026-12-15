package dev.florian.llm.adapter.attention

import org.ejml.simple.SimpleMatrix
import dev.florian.llm.port.attention.AttentionHeadComputation

class MultiHeadAttention(
    private val heads: List<AttentionHeadComputation>,
    private val outputWeights: SimpleMatrix
) {
    fun compute(queryInput: SimpleMatrix, memory: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix {
        require(heads.isNotEmpty()) {
            "Multi-head attention requires at least one head"
        }

        val headOutputs: List<SimpleMatrix> = heads.map { head: AttentionHeadComputation ->
            head.compute(queryInput, memory, mask)
        }
        val concatenated: SimpleMatrix = headOutputs.reduce { acc: SimpleMatrix, matrix: SimpleMatrix ->
            acc.concatColumns(matrix)
        }

        require(concatenated.numCols == outputWeights.numRows) {
            "Concatenated dimension must match output weights rows"
        }

        return concatenated.mult(outputWeights)
    }

    fun compute(input: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix = compute(input, input, mask)

    fun compute(input: SimpleMatrix): SimpleMatrix = compute(input, input, null)
}
