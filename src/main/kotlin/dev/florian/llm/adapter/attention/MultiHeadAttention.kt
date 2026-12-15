package dev.florian.llm.adapter.attention

import org.ejml.simple.SimpleMatrix

class MultiHeadAttention(
    private val heads: List<AttentionHead>,
    private val outputWeights: SimpleMatrix
) {
    fun compute(input: SimpleMatrix): SimpleMatrix {
        require(heads.isNotEmpty()) {
            "Multi-head attention requires at least one head"
        }

        val headOutputs: List<SimpleMatrix> = heads.map { head: AttentionHead -> head.compute(input) }
        val concatenated: SimpleMatrix = headOutputs.reduce { acc: SimpleMatrix, matrix: SimpleMatrix ->
            acc.concatColumns(matrix)
        }

        require(concatenated.numCols == outputWeights.numRows) {
            "Concatenated dimension must match output weights rows"
        }

        return concatenated.mult(outputWeights)
    }
}
