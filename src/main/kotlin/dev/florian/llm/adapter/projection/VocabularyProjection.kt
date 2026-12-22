package dev.florian.llm.adapter.projection

import org.ejml.simple.SimpleMatrix

class VocabularyProjection(
    private val weights: SimpleMatrix,
    private val bias: SimpleMatrix
) {
    fun projectToLogits(input: SimpleMatrix): SimpleMatrix {
        require(input.numCols == weights.numRows) {
            "Input dimension must match vocabulary weights rows"
        }
        require(bias.numRows == 1 && bias.numCols == weights.numCols) {
            "Vocabulary bias must be a single row matching the vocabulary size"
        }

        val logits: SimpleMatrix = input.mult(weights)
        for (row: Int in 0 until logits.numRows) {
            for (column: Int in 0 until logits.numCols) {
                logits[row, column] += bias[0, column]
            }
        }
        return logits
    }
}
