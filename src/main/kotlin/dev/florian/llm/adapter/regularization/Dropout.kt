package dev.florian.llm.adapter.regularization

import org.ejml.simple.SimpleMatrix
import kotlin.random.Random

class Dropout(
    private val probability: Double,
    private val random: Random = Random.Default
) {
    init {
        require(probability.isFinite() && probability >= 0.0 && probability < 1.0) {
            "Dropout probability must be finite and within [0, 1)"
        }
    }

    fun apply(input: SimpleMatrix, training: Boolean): SimpleMatrix {
        if (!training || probability == 0.0) {
            return input.copy()
        }
        val result: SimpleMatrix = SimpleMatrix(input.numRows, input.numCols)
        for (row: Int in 0 until input.numRows) {
            for (column: Int in 0 until input.numCols) {
                result[row, column] = if (random.nextDouble() < probability) 0.0
                    else input[row, column] / (1.0 - probability)
            }
        }
        return result
    }
}
