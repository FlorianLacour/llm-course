package dev.florian.llm.adapter.normalization

import org.ejml.simple.SimpleMatrix
import kotlin.math.sqrt

class LayerNorm(
    private val gamma: SimpleMatrix,
    private val beta: SimpleMatrix,
    private val epsilon: Double = 1e-5
) {
    init {
        require(epsilon.isFinite() && epsilon > 0.0) { "Epsilon must be finite and positive" }
        require(gamma.numRows == 1 && gamma.numCols > 0) { "Gamma must be a non-empty row" }
        require(beta.numRows == 1 && beta.numCols == gamma.numCols) { "Beta must match gamma shape" }
    }

    fun normalize(input: SimpleMatrix): SimpleMatrix {
        require(input.numCols == gamma.numCols) { "Input dimension must match normalization parameters" }
        val result: SimpleMatrix = SimpleMatrix(input.numRows, input.numCols)
        for (row: Int in 0 until input.numRows) {
            var mean: Double = 0.0
            for (column: Int in 0 until input.numCols) {
                mean += input[row, column]
            }
            mean /= input.numCols
            var variance: Double = 0.0
            for (column: Int in 0 until input.numCols) {
                val centered: Double = input[row, column] - mean
                variance += centered * centered
            }
            variance /= input.numCols
            val divisor: Double = sqrt(variance + epsilon)
            for (column: Int in 0 until input.numCols) {
                result[row, column] = gamma[0, column] * (input[row, column] - mean) / divisor + beta[0, column]
            }
        }
        return result
    }
}
