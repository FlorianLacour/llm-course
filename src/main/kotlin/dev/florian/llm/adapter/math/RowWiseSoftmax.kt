package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix

class RowWiseSoftmax {
    fun compute(scores: SimpleMatrix): SimpleMatrix {
        require(scores.numCols > 0) { "Scores must have at least one column" }
        require((0 until scores.numRows).all { row: Int ->
            (0 until scores.numCols).all { column: Int -> scores[row, column].isFinite() }
        }) { "Scores must be finite" }

        val result: SimpleMatrix = SimpleMatrix(scores.numRows, scores.numCols)
        for (i: Int in 0 until scores.numRows) {
            var max: Double = Double.NEGATIVE_INFINITY
            for (j: Int in 0 until scores.numCols) {
                if (scores[i, j] > max) {
                    max = scores[i, j]
                }
            }
            var sum: Double = 0.0
            for (j: Int in 0 until scores.numCols) {
                result[i, j] = Math.exp(scores[i, j] - max)
                sum += result[i, j]
            }
            for (j: Int in 0 until scores.numCols) {
                result[i, j] /= sum
            }
        }
        return result
    }
}
