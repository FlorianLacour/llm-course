package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ReluBackwardTest {
    private val relu: Relu = Relu()

    @Test
    fun `uses forward input signs and preserves negative received gradients on active coordinates`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(2.0, -1.0, 3.0), doubleArrayOf(-3.0, 4.0, -2.0))
        val received: SimpleMatrix = matrix(doubleArrayOf(5.0, -2.0, -4.0), doubleArrayOf(7.0, -6.0, -8.0))

        val gradient: SimpleMatrix = relu.backward(input, received)

        assertMatrixEquals(matrix(doubleArrayOf(5.0, 0.0, -4.0), doubleArrayOf(0.0, -6.0, 0.0)), gradient)
    }

    @Test
    fun `chooses zero derivative at both signed zeros`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(0.0, -0.0))

        assertMatrixEquals(SimpleMatrix(1, 2), relu.backward(input, matrix(doubleArrayOf(3.0, -4.0))))
    }

    @Test
    fun `zero received gradient gives zero input gradient`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(-2.0, 0.0, 3.0))

        assertMatrixEquals(SimpleMatrix(1, 3), relu.backward(input, SimpleMatrix(1, 3)))
    }

    @Test
    fun `returns independent storage and preserves both arguments`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(2.0, -3.0))
        val received: SimpleMatrix = matrix(doubleArrayOf(-4.0, 5.0))
        val savedInput: SimpleMatrix = input.copy()
        val savedReceived: SimpleMatrix = received.copy()

        val gradient: SimpleMatrix = relu.backward(input, received)
        gradient[0, 0] = 100.0
        gradient[0, 1] = 200.0

        assertTrue(input.isIdentical(savedInput, 0.0))
        assertTrue(received.isIdentical(savedReceived, 0.0))
    }

    @Test
    fun `matches centered differences away from the non differentiable point`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, -2.0, 0.5), doubleArrayOf(-3.0, 4.0, -0.25))
        val received: SimpleMatrix = matrix(doubleArrayOf(-2.0, 3.0, 4.0), doubleArrayOf(5.0, -6.0, 7.0))
        val gradient: SimpleMatrix = relu.backward(input, received)
        val epsilon: Double = 1e-6

        for (row: Int in 0 until input.numRows) {
            for (column: Int in 0 until input.numCols) {
                val above: SimpleMatrix = input.copy()
                val below: SimpleMatrix = input.copy()
                above[row, column] += epsilon
                below[row, column] -= epsilon
                val numerical: Double = (weightedOutput(above, received) - weightedOutput(below, received)) / (2.0 * epsilon)
                assertEquals(numerical, gradient[row, column], 1e-8, "Gradient at [$row, $column]")
            }
        }
    }

    @Test
    fun `rejects incompatible shapes including equal entry counts`() {
        for (received: SimpleMatrix in listOf(SimpleMatrix(1, 6), SimpleMatrix(3, 2), SimpleMatrix(2, 2))) {
            assertThrows(IllegalArgumentException::class.java) {
                relu.backward(SimpleMatrix(2, 3), received)
            }
        }
    }

    private fun weightedOutput(input: SimpleMatrix, received: SimpleMatrix): Double {
        val output: SimpleMatrix = relu.apply(input)
        var sum: Double = 0.0
        for (row: Int in 0 until output.numRows) {
            for (column: Int in 0 until output.numCols) {
                sum += output[row, column] * received[row, column]
            }
        }
        return sum
    }

    private fun matrix(vararg rows: DoubleArray): SimpleMatrix = SimpleMatrix(arrayOf(*rows))

    private fun assertMatrixEquals(expected: SimpleMatrix, actual: SimpleMatrix) {
        assertEquals(expected.numRows, actual.numRows)
        assertEquals(expected.numCols, actual.numCols)
        for (row: Int in 0 until expected.numRows) {
            for (column: Int in 0 until expected.numCols) {
                assertEquals(expected[row, column], actual[row, column], 1e-12)
            }
        }
    }
}
