package dev.florian.llm.adapter.loss

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class HalfMeanSquaredErrorTest {
    private val loss: HalfMeanSquaredError = HalfMeanSquaredError()

    @Test
    fun `computes the scalar example from the lesson`() {
        assertEquals(8.0, loss.compute(matrix(doubleArrayOf(2.0)), matrix(doubleArrayOf(6.0))), 1e-12)
    }

    @Test
    fun `backward returns the scalar prediction gradient`() {
        assertMatrixEquals(matrix(doubleArrayOf(-4.0)),
            loss.backward(matrix(doubleArrayOf(2.0)), matrix(doubleArrayOf(6.0))))
    }

    @Test
    fun `averages the batch loss and its prediction gradients`() {
        val predictions: SimpleMatrix = matrix(doubleArrayOf(8.0), doubleArrayOf(6.0))
        val targets: SimpleMatrix = matrix(doubleArrayOf(10.0), doubleArrayOf(10.0))

        assertEquals(5.0, loss.compute(predictions, targets), 1e-12)
        assertMatrixEquals(matrix(doubleArrayOf(-1.0), doubleArrayOf(-2.0)), loss.backward(predictions, targets))
    }

    @Test
    fun `reduction includes rows and columns exactly once`() {
        val predictions: SimpleMatrix = matrix(doubleArrayOf(2.0, -4.0), doubleArrayOf(0.0, 2.0))
        val targets: SimpleMatrix = SimpleMatrix(2, 2)

        assertEquals(3.0, loss.compute(predictions, targets), 1e-12)
        assertMatrixEquals(matrix(doubleArrayOf(0.5, -1.0), doubleArrayOf(0.0, 0.5)),
            loss.backward(predictions, targets))
    }

    @Test
    fun `identical predictions and targets have zero loss and gradient`() {
        val values: SimpleMatrix = matrix(doubleArrayOf(-2.0, 3.0))

        assertEquals(0.0, loss.compute(values, values), 0.0)
        assertMatrixEquals(SimpleMatrix(1, 2), loss.backward(values, values))
    }

    @Test
    fun `preserves predictions and targets and returns an independent gradient`() {
        val predictions: SimpleMatrix = matrix(doubleArrayOf(1.0, -2.0))
        val targets: SimpleMatrix = matrix(doubleArrayOf(3.0, 4.0))
        val originalPredictions: SimpleMatrix = predictions.copy()
        val originalTargets: SimpleMatrix = targets.copy()

        loss.compute(predictions, targets)
        val gradient: SimpleMatrix = loss.backward(predictions, targets)
        gradient[0, 0] = 100.0

        assertTrue(predictions.isIdentical(originalPredictions, 0.0))
        assertTrue(targets.isIdentical(originalTargets, 0.0))
    }

    @Test
    fun `backward matches centered finite differences on a rectangular matrix`() {
        val predictions: SimpleMatrix = matrix(doubleArrayOf(1.0, -2.0, 0.5), doubleArrayOf(3.0, 0.0, -1.0))
        val targets: SimpleMatrix = matrix(doubleArrayOf(0.0, 1.0, -0.5), doubleArrayOf(2.0, -1.0, 0.0))
        val gradient: SimpleMatrix = loss.backward(predictions, targets)
        val epsilon: Double = 1e-6

        for (row: Int in 0 until predictions.numRows) {
            for (column: Int in 0 until predictions.numCols) {
                val above: SimpleMatrix = predictions.copy()
                val below: SimpleMatrix = predictions.copy()
                above[row, column] += epsilon
                below[row, column] -= epsilon
                val numerical: Double = (loss.compute(above, targets) - loss.compute(below, targets)) / (2.0 * epsilon)
                assertEquals(numerical, gradient[row, column], 1e-8, "Gradient at [$row, $column]")
            }
        }
    }

    @Test
    fun `rejects different shapes including shapes with the same entry count`() {
        for (targets: SimpleMatrix in listOf(SimpleMatrix(1, 4), SimpleMatrix(2, 3))) {
            assertThrows(IllegalArgumentException::class.java) { loss.compute(SimpleMatrix(2, 2), targets) }
            assertThrows(IllegalArgumentException::class.java) { loss.backward(SimpleMatrix(2, 2), targets) }
        }
    }

    @Test
    fun `rejects empty matrices`() {
        for (empty: SimpleMatrix in listOf(SimpleMatrix(0, 2), SimpleMatrix(2, 0))) {
            assertThrows(IllegalArgumentException::class.java) { loss.compute(empty, empty) }
            assertThrows(IllegalArgumentException::class.java) { loss.backward(empty, empty) }
        }
    }

    @Test
    fun `rejects non finite predictions and targets`() {
        val finite: SimpleMatrix = matrix(doubleArrayOf(1.0))
        for (value: Double in listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            val invalid: SimpleMatrix = matrix(doubleArrayOf(value))
            assertThrows(IllegalArgumentException::class.java) { loss.compute(invalid, finite) }
            assertThrows(IllegalArgumentException::class.java) { loss.compute(finite, invalid) }
            assertThrows(IllegalArgumentException::class.java) { loss.backward(invalid, finite) }
            assertThrows(IllegalArgumentException::class.java) { loss.backward(finite, invalid) }
        }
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
