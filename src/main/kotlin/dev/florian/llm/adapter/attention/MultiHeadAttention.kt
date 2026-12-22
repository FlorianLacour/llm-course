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
        val totalColumns: Int = headOutputs.sumOf { output: SimpleMatrix -> output.numCols }
        require(totalColumns == outputWeights.numRows) {
            "Concatenated dimension must match output weights rows"
        }
        require(headOutputs.all { output: SimpleMatrix -> output.numRows == queryInput.numRows }) {
            "Head outputs must have one row per query token"
        }

        val concatenated: SimpleMatrix = SimpleMatrix(queryInput.numRows, totalColumns)
        var columnOffset: Int = 0
        for (output: SimpleMatrix in headOutputs) {
            concatenated.insertIntoThis(0, columnOffset, output)
            columnOffset += output.numCols
        }

        return concatenated.mult(outputWeights)
    }

    fun compute(input: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix = compute(input, input, mask)

    fun compute(input: SimpleMatrix): SimpleMatrix = compute(input, input, null)
}
