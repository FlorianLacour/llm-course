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
}
