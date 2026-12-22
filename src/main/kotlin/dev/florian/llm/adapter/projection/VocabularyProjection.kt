package dev.florian.llm.adapter.projection

import dev.florian.llm.model.projection.LinearProjectionGradients
import org.ejml.simple.SimpleMatrix

class VocabularyProjection(
    private val weights: SimpleMatrix,
    private val bias: SimpleMatrix
) {
    fun projectToLogits(input: SimpleMatrix): SimpleMatrix {
        validateInput(input)

        val logits: SimpleMatrix = input.mult(weights)
        for (row: Int in 0 until logits.numRows) {
            for (column: Int in 0 until logits.numCols) {
                logits[row, column] += bias[0, column]
            }
        }
        return logits
    }

    /**
     * X = input from the forward pass; G = outputGradient = dL/dY, received from the next operation.
     * Shapes: X is n x dIn, W is dIn x dOut, and G is n x dOut.
     * Return dX = G W^T, dW = X^T G, and db = sum of G's rows (shape 1 x dOut).
     * Do not average G again or update parameters here; use the weights from the forward pass.
     */
    fun backward(input: SimpleMatrix, outputGradient: SimpleMatrix): LinearProjectionGradients {
        validateInput(input)
        require(outputGradient.numRows == input.numRows && outputGradient.numCols == weights.numCols) {
            "Output gradient shape must match the projected logits shape"
        }
        val inputGradient: SimpleMatrix = outputGradient.mult(weights.transpose())
        val weightGradient: SimpleMatrix = input.transpose().mult(outputGradient)
        val biasGradient: SimpleMatrix = SimpleMatrix(1, outputGradient.numCols)
        for (column: Int in 0 until outputGradient.numCols) {
            var sum: Double = 0.0
            for (row: Int in 0 until outputGradient.numRows) {
                sum += outputGradient[row, column]
            }
            biasGradient[0, column] = sum
        }
        return LinearProjectionGradients(inputGradient, weightGradient, biasGradient)
    }

    private fun validateInput(input: SimpleMatrix) {
        require(input.numCols == weights.numRows) {
            "Input dimension must match vocabulary weights rows"
        }
        require(bias.numRows == 1 && bias.numCols == weights.numCols) {
            "Vocabulary bias must be a single row matching the vocabulary size"
        }

    }
}
