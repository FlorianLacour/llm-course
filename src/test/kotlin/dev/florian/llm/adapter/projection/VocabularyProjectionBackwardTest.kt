package dev.florian.llm.adapter.projection

import dev.florian.llm.adapter.loss.HalfMeanSquaredError
import dev.florian.llm.model.projection.LinearProjectionGradients
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class VocabularyProjectionBackwardTest {
    @Test
    fun `returns rectangular input weight and shared bias gradients without averaging`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(-1.0, 3.0))
        val weights: SimpleMatrix = weights()
        val outputGradient: SimpleMatrix = matrix(doubleArrayOf(2.0, -1.0, 3.0), doubleArrayOf(-2.0, 4.0, 1.0))

        val gradients: LinearProjectionGradients = VocabularyProjection(weights, SimpleMatrix(1, 3))
            .backward(input, outputGradient)

        assertMatrixEquals(matrix(doubleArrayOf(-3.0, 5.0), doubleArrayOf(5.0, 6.0)), gradients.inputGradient)
        assertMatrixEquals(matrix(doubleArrayOf(4.0, -5.0, 2.0), doubleArrayOf(-2.0, 10.0, 9.0)), gradients.weightGradient)
        assertMatrixEquals(matrix(doubleArrayOf(0.0, 3.0, 4.0)), gradients.biasGradient)
    }

    @Test
    fun `zero output gradients produce zero input and parameter gradients`() {
        val gradients: LinearProjectionGradients = VocabularyProjection(weights(), SimpleMatrix(1, 3))
            .backward(SimpleMatrix(2, 2), SimpleMatrix(2, 3))

        assertMatrixEquals(SimpleMatrix(2, 2), gradients.inputGradient)
        assertMatrixEquals(SimpleMatrix(2, 3), gradients.weightGradient)
        assertMatrixEquals(SimpleMatrix(1, 3), gradients.biasGradient)
    }

    @Test
    fun `preserves forward inputs parameters and received gradient`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(-1.0, 3.0))
        val weights: SimpleMatrix = weights()
        val bias: SimpleMatrix = matrix(doubleArrayOf(0.5, -1.0, 2.0))
        val outputGradient: SimpleMatrix = matrix(doubleArrayOf(2.0, -1.0, 3.0), doubleArrayOf(-2.0, 4.0, 1.0))
        val matrices: List<SimpleMatrix> = listOf(input, weights, bias, outputGradient)
        val originals: List<SimpleMatrix> = matrices.map { value: SimpleMatrix -> value.copy() }

        val gradients: LinearProjectionGradients = VocabularyProjection(weights, bias).backward(input, outputGradient)
        gradients.inputGradient[0, 0] = 100.0
        gradients.weightGradient[0, 0] = 200.0
        gradients.biasGradient[0, 0] = 300.0

        for (index: Int in matrices.indices) {
            assertTrue(matrices[index].isIdentical(originals[index], 0.0))
        }
    }

    @Test
    fun `matches finite differences through the loss for inputs weights and bias`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(-1.0, 3.0))
        val weights: SimpleMatrix = weights()
        val bias: SimpleMatrix = matrix(doubleArrayOf(0.5, -1.0, 2.0))
        val targets: SimpleMatrix = matrix(doubleArrayOf(0.0, 1.0, -1.0), doubleArrayOf(2.0, 0.0, 3.0))
        val projection: VocabularyProjection = VocabularyProjection(weights, bias)
        val loss: HalfMeanSquaredError = HalfMeanSquaredError()
        val predictions: SimpleMatrix = projection.projectToLogits(input)
        val gradients: LinearProjectionGradients = projection.backward(input, loss.backward(predictions, targets))
        val evaluateLoss: () -> Double = { loss.compute(projection.projectToLogits(input), targets) }

        assertNumericalGradient(input, gradients.inputGradient, evaluateLoss)
        assertNumericalGradient(weights, gradients.weightGradient, evaluateLoss)
        assertNumericalGradient(bias, gradients.biasGradient, evaluateLoss)
    }

    @Test
    fun `rejects incompatible input parameters and output gradient shapes`() {
        val projection: VocabularyProjection = VocabularyProjection(weights(), SimpleMatrix(1, 3))
        assertThrows(IllegalArgumentException::class.java) {
            projection.backward(SimpleMatrix(2, 4), SimpleMatrix(2, 3))
        }
        for (gradient: SimpleMatrix in listOf(SimpleMatrix(1, 3), SimpleMatrix(2, 2))) {
            assertThrows(IllegalArgumentException::class.java) {
                projection.backward(SimpleMatrix(2, 2), gradient)
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            VocabularyProjection(weights(), SimpleMatrix(2, 3)).backward(SimpleMatrix(2, 2), SimpleMatrix(2, 3))
        }
    }

    private fun weights(): SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0, -1.0), doubleArrayOf(0.0, 1.0, 2.0))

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

    private fun assertNumericalGradient(values: SimpleMatrix, gradient: SimpleMatrix, evaluateLoss: () -> Double) {
        assertEquals(values.numRows, gradient.numRows)
        assertEquals(values.numCols, gradient.numCols)
        val epsilon: Double = 1e-6
        for (row: Int in 0 until values.numRows) {
            for (column: Int in 0 until values.numCols) {
                val original: Double = values[row, column]
                val numerical: Double
                try {
                    values[row, column] = original + epsilon
                    val above: Double = evaluateLoss()
                    values[row, column] = original - epsilon
                    val below: Double = evaluateLoss()
                    numerical = (above - below) / (2.0 * epsilon)
                } finally {
                    values[row, column] = original
                }
                assertEquals(numerical, gradient[row, column], 1e-7, "Gradient at [$row, $column]")
            }
        }
    }
}
