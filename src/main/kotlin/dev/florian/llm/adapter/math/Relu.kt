package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix

class Relu {
    fun apply(input: SimpleMatrix): SimpleMatrix {
        val result: SimpleMatrix = SimpleMatrix(input.numRows, input.numCols)
        for (i: Int in 0 until input.numRows) {
            for (j: Int in 0 until input.numCols) {
                result[i, j] = maxOf(0.0, input[i, j])
            }
        }
        return result
    }

    /**
     * input is Z before ReLU in the forward pass; outputGradient is dL/dH for H = ReLU(Z).
     * Return a new matrix dL/dZ of the same shape, without changing either argument.
     * At Z = 0, use the conventional derivative 0; no additional averaging is needed.
     */
    fun backward(input: SimpleMatrix, outputGradient: SimpleMatrix): SimpleMatrix {
        require(input.numRows == outputGradient.numRows && input.numCols == outputGradient.numCols) {
            "Output gradient shape must match the ReLU input shape"
        }
        val inputGradient: SimpleMatrix = SimpleMatrix(input.numRows, input.numCols)
        for (i: Int in 0 until input.numRows) {
            for (j: Int in 0 until input.numCols) {
                inputGradient[i, j] = if (input[i, j] > 0) {
                    outputGradient[i, j]
                } else {
                    0.0
                }
            }
        }
        return inputGradient
    }
}
