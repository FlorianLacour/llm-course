package dev.florian.llm.adapter.feedforward

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class PositionWiseFeedForwardTest {
    @Test
    fun `expands applies bias and relu then returns to input dimension`() {
        val result: SimpleMatrix = example().compute(matrix(doubleArrayOf(1.0, -2.0), doubleArrayOf(-1.0, 2.0)))
        assertMatrixEquals(matrix(doubleArrayOf(2.5, -0.5), doubleArrayOf(0.5, 2.5)), result)
    }

    @Test
    fun `each token is transformed independently with shared weights`() {
        val network: PositionWiseFeedForward = example()
        val first: SimpleMatrix = network.compute(matrix(doubleArrayOf(1.0, -2.0)))
        val together: SimpleMatrix = network.compute(matrix(doubleArrayOf(1.0, -2.0), doubleArrayOf(99.0, 20.0)))
        assertEquals(first.get(0, 0), together.get(0, 0), 1e-12)
        assertEquals(first.get(0, 1), together.get(0, 1), 1e-12)
    }

    @Test
    fun `preserves inputs and parameters`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, -2.0))
        val w1: SimpleMatrix = SimpleMatrix.identity(2)
        val b1: SimpleMatrix = matrix(doubleArrayOf(1.0, 1.0))
        val w2: SimpleMatrix = SimpleMatrix.identity(2)
        val b2: SimpleMatrix = matrix(doubleArrayOf(0.5, -0.5))
        val matrices: List<SimpleMatrix> = listOf(input, w1, b1, w2, b2)
        val originals: List<SimpleMatrix> = matrices.map { it.copy() }
        val result: SimpleMatrix = PositionWiseFeedForward(w1, b1, w2, b2).compute(input)
        result.set(0, 0, 99.0)
        for (index: Int in matrices.indices) {
            assertTrue(matrices[index].isIdentical(originals[index], 0.0))
        }
    }

    @Test
    fun `rejects incompatible weights biases and output dimension`() {
        val validWeight: SimpleMatrix = SimpleMatrix.identity(2)
        val validBias: SimpleMatrix = SimpleMatrix(1, 2)
        val invalid: List<PositionWiseFeedForward> = listOf(
            PositionWiseFeedForward(SimpleMatrix(3, 2), validBias, validWeight, validBias),
            PositionWiseFeedForward(validWeight, SimpleMatrix(2, 2), validWeight, validBias),
            PositionWiseFeedForward(validWeight, SimpleMatrix(1, 3), validWeight, validBias),
            PositionWiseFeedForward(validWeight, validBias, SimpleMatrix(3, 2), validBias),
            PositionWiseFeedForward(validWeight, validBias, validWeight, SimpleMatrix(2, 2)),
            PositionWiseFeedForward(validWeight, validBias, validWeight, SimpleMatrix(1, 3)),
            PositionWiseFeedForward(validWeight, validBias, SimpleMatrix(2, 3), SimpleMatrix(1, 3))
        )
        for (network: PositionWiseFeedForward in invalid) {
            assertThrows(IllegalArgumentException::class.java) {
                network.compute(matrix(doubleArrayOf(1.0, 2.0)))
            }
        }
    }

    private fun example(): PositionWiseFeedForward = PositionWiseFeedForward(
        matrix(doubleArrayOf(1.0, -1.0, 1.0), doubleArrayOf(0.0, 1.0, 1.0)),
        matrix(doubleArrayOf(1.0, 0.0, -1.0)),
        matrix(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0), doubleArrayOf(1.0, 1.0)),
        matrix(doubleArrayOf(0.5, -0.5))
    )

    private fun matrix(vararg rows: DoubleArray): SimpleMatrix = SimpleMatrix(arrayOf(*rows))

    private fun assertMatrixEquals(expected: SimpleMatrix, actual: SimpleMatrix) {
        assertEquals(expected.numRows, actual.numRows)
        assertEquals(expected.numCols, actual.numCols)
        for (row: Int in 0 until expected.numRows) {
            for (column: Int in 0 until expected.numCols) {
                assertEquals(expected.get(row, column), actual.get(row, column), 1e-12)
            }
        }
    }
}
