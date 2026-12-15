package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix

class RowWiseSoftmax {
    fun compute(scores: SimpleMatrix): SimpleMatrix {
        require(scores.numCols > 0) { "Scores must have at least one column" }
        require((0 until scores.numRows).all { row: Int ->
            (0 until scores.numCols).all { column: Int ->
                val score: Double = scores[row, column]
                score.isFinite() || score == Double.NEGATIVE_INFINITY
            }
        }) { "Scores must be finite or negative infinity" }
        require((0 until scores.numRows).all { row: Int ->
            (0 until scores.numCols).any { column: Int -> scores[row, column].isFinite() }
        }) { "Each row must contain at least one unmasked score" }

        return normalizeRows(scores)
    }

    private fun normalizeRows(scores: SimpleMatrix): SimpleMatrix {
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
