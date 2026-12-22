package dev.florian.llm.adapter.feedforward

import dev.florian.llm.adapter.math.Relu
import dev.florian.llm.model.feedforward.FeedForwardGradients
import dev.florian.llm.model.feedforward.FeedForwardPass
import dev.florian.llm.port.feedforward.FeedForward
import org.ejml.simple.SimpleMatrix

class PositionWiseFeedForward(
    private val inputWeights: SimpleMatrix,
    private val inputBias: SimpleMatrix,
    private val outputWeights: SimpleMatrix,
    private val outputBias: SimpleMatrix,
    private val activation: Relu = Relu()
) : FeedForward {
    override fun compute(input: SimpleMatrix): SimpleMatrix = forward(input).output

    fun forward(input: SimpleMatrix): FeedForwardPass {
        validateInput(input)

        val hidden: SimpleMatrix = input.mult(inputWeights)
        addBiasToRows(hidden, inputBias)
        val activated: SimpleMatrix = activation.apply(hidden)
        val output: SimpleMatrix = activated.mult(outputWeights)
        addBiasToRows(output, outputBias)
        return FeedForwardPass(input.copy(), hidden, activated, output)
    }

    /**
     * pass contains X, Z and H from the forward pass; outputGradient is G = dL/dY.
     * Reverse order: output linear projection, ReLU, input linear projection.
     * Return dX, dW1, db1, dW2 and db2; do not average again or update parameters.
     * Reuse activation.backward for the ReLU step, with pass.preActivation as its input.
     */
    fun backward(pass: FeedForwardPass, outputGradient: SimpleMatrix): FeedForwardGradients {
        validateInput(pass.input)
        require(pass.preActivation.numRows == pass.input.numRows && pass.preActivation.numCols == inputWeights.numCols) {
            "Pre-activation shape must match the forward hidden shape"
        }
        require(pass.activated.numRows == pass.input.numRows && pass.activated.numCols == inputWeights.numCols) {
            "Activated shape must match the forward hidden shape"
        }
        require(pass.output.numRows == pass.input.numRows && pass.output.numCols == outputWeights.numCols) {
            "Forward output shape must match the projected output shape"
        }
        require(outputGradient.numRows == pass.output.numRows && outputGradient.numCols == pass.output.numCols) {
            "Output gradient shape must match the forward output shape"
        }

        val outputWeightGradient: SimpleMatrix = pass.activated.transpose().mult(outputGradient)
        val outputBiasGradient: SimpleMatrix = SimpleMatrix(1, outputGradient.numCols)
        for (column: Int in 0 until outputGradient.numCols) {
            var sum: Double = 0.0
            for (row: Int in 0 until outputGradient.numRows) {
                sum += outputGradient[row, column]
            }
            outputBiasGradient[0, column] = sum
        }
        val hiddenGradient: SimpleMatrix = outputGradient.mult(outputWeights.transpose())
        val preActivationGradient: SimpleMatrix = activation.backward(pass.preActivation, hiddenGradient)
        val inputWeightGradient: SimpleMatrix = pass.input.transpose().mult(preActivationGradient)
        val inputBiasGradient: SimpleMatrix = SimpleMatrix(1, preActivationGradient.numCols)
        for (column: Int in 0 until preActivationGradient.numCols) {
            var sum: Double = 0.0
            for (row: Int in 0 until preActivationGradient.numRows) {
                sum += preActivationGradient[row, column]
            }
            inputBiasGradient[0, column] = sum
        }

        val inputGradient: SimpleMatrix = preActivationGradient.mult(inputWeights.transpose())
        return FeedForwardGradients(
            inputGradient = inputGradient,
            inputWeightGradient = inputWeightGradient,
            inputBiasGradient = inputBiasGradient,
            outputWeightGradient = outputWeightGradient,
            outputBiasGradient = outputBiasGradient
        )
    }

    private fun validateInput(input: SimpleMatrix) {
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

    }

    private fun addBiasToRows(target: SimpleMatrix, bias: SimpleMatrix) {
        for (row: Int in 0 until target.numRows) {
            for (column: Int in 0 until target.numCols) {
                target[row, column] += bias[0, column]
            }
        }
    }
}
