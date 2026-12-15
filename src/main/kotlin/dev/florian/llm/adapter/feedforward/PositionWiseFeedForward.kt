package dev.florian.llm.adapter.feedforward

import dev.florian.llm.adapter.math.Relu
import dev.florian.llm.port.feedforward.FeedForward
import org.ejml.simple.SimpleMatrix

class PositionWiseFeedForward(
    private val inputWeights: SimpleMatrix,
    private val inputBias: SimpleMatrix,
    private val outputWeights: SimpleMatrix,
    private val outputBias: SimpleMatrix,
    private val activation: Relu = Relu()
) : FeedForward {
    override fun compute(input: SimpleMatrix): SimpleMatrix {
        require(input.numCols == inputWeights.numRows) {
            "Input dimension must match input weights rows"
        }
        require(inputBias.numRows == 1 && inputBias.numCols == inputWeights.numCols) {
            "Input bias must be a single row matching the hidden dimension"
        }
        require(outputWeights.numRows == inputWeights.numCols) {
            "Output weights rows must match the hidden dimension"
        }
        require(outputWeights.numCols == input.numCols) {
            "Output dimension must match input dimension"
        }
        require(outputBias.numRows == 1 && outputBias.numCols == outputWeights.numCols) {
            "Output bias must be a single row matching the output dimension"
        }

        val hidden: SimpleMatrix = input.mult(inputWeights)
        addBiasToRows(hidden, inputBias)
        val activated: SimpleMatrix = activation.apply(hidden)
        val output: SimpleMatrix = activated.mult(outputWeights)
        addBiasToRows(output, outputBias)
        return output
    }

    private fun addBiasToRows(target: SimpleMatrix, bias: SimpleMatrix) {
        for (row: Int in 0 until target.numRows) {
            for (column: Int in 0 until target.numCols) {
                target[row, column] += bias[0, column]
            }
        }
    }
}
