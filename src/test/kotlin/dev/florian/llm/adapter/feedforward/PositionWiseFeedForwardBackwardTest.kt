package dev.florian.llm.adapter.feedforward

import dev.florian.llm.adapter.loss.HalfMeanSquaredError
import dev.florian.llm.model.feedforward.FeedForwardGradients
import dev.florian.llm.model.feedforward.FeedForwardPass
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class PositionWiseFeedForwardBackwardTest {
    @Test
    fun `forward exposes intermediate values and snapshots the original input`() {
        val network: PositionWiseFeedForward = network()
        val input: SimpleMatrix = input()
        val pass: FeedForwardPass = network.forward(input)

        assertMatrixEquals(input, pass.input)
        assertMatrixEquals(matrix(doubleArrayOf(2.25, 0.5, 0.25), doubleArrayOf(-1.25, 2.5, -0.25)), pass.preActivation)
        assertMatrixEquals(matrix(doubleArrayOf(2.25, 0.5, 0.25), doubleArrayOf(0.0, 2.5, 0.0)), pass.activated)
        assertMatrixEquals(matrix(doubleArrayOf(2.75, 4.25), doubleArrayOf(-2.0, 1.0)), pass.output)
        assertMatrixEquals(network.compute(input), pass.output)

        input[0, 0] = 100.0
        assertEquals(1.0, pass.input[0, 0], 0.0)
    }

    @Test
    fun `returns all five gradients through expanded hidden coordinates without averaging`() {
        val network: PositionWiseFeedForward = network()
        val gradients: FeedForwardGradients = network.backward(network.forward(input()), received())

        assertMatrixEquals(matrix(doubleArrayOf(5.0, -7.5), doubleArrayOf(-5.0, 5.0)), gradients.inputGradient)
        assertMatrixEquals(matrix(doubleArrayOf(0.0, -12.5, 5.0), doubleArrayOf(0.0, 0.0, 10.0)), gradients.inputWeightGradient)
        assertMatrixEquals(matrix(doubleArrayOf(0.0, 2.5, 5.0)), gradients.inputBiasGradient)
        assertMatrixEquals(matrix(doubleArrayOf(4.5, -2.25), doubleArrayOf(-6.5, 9.5), doubleArrayOf(0.5, -0.25)),
            gradients.outputWeightGradient)
        assertMatrixEquals(matrix(doubleArrayOf(-1.0, 3.0)), gradients.outputBiasGradient)
    }

    @Test
    fun `zero received gradient gives zero derivatives for every parameter and input`() {
        val network: PositionWiseFeedForward = network()
        val gradients: FeedForwardGradients = network.backward(network.forward(input()), SimpleMatrix(2, 2))

        assertMatrixEquals(SimpleMatrix(2, 2), gradients.inputGradient)
        assertMatrixEquals(SimpleMatrix(2, 3), gradients.inputWeightGradient)
        assertMatrixEquals(SimpleMatrix(1, 3), gradients.inputBiasGradient)
        assertMatrixEquals(SimpleMatrix(3, 2), gradients.outputWeightGradient)
        assertMatrixEquals(SimpleMatrix(1, 2), gradients.outputBiasGradient)
    }

    @Test
    fun `inactive and zero hidden coordinates block gradients but output bias still receives them`() {
        val network: PositionWiseFeedForward = PositionWiseFeedForward(
            SimpleMatrix.identity(2), SimpleMatrix(1, 2), SimpleMatrix.identity(2), SimpleMatrix(1, 2)
        )
        val gradients: FeedForwardGradients = network.backward(
            network.forward(matrix(doubleArrayOf(0.0, -2.0))), matrix(doubleArrayOf(3.0, -4.0))
        )

        assertMatrixEquals(SimpleMatrix(1, 2), gradients.inputGradient)
        assertMatrixEquals(SimpleMatrix(2, 2), gradients.inputWeightGradient)
        assertMatrixEquals(SimpleMatrix(1, 2), gradients.inputBiasGradient)
        assertMatrixEquals(SimpleMatrix(2, 2), gradients.outputWeightGradient)
        assertMatrixEquals(matrix(doubleArrayOf(3.0, -4.0)), gradients.outputBiasGradient)
    }

    @Test
    fun `preserves forward values parameters and received gradient and returns independent matrices`() {
        val input: SimpleMatrix = input()
        val inputWeights: SimpleMatrix = inputWeights()
        val inputBias: SimpleMatrix = inputBias()
        val outputWeights: SimpleMatrix = outputWeights()
        val outputBias: SimpleMatrix = outputBias()
        val network: PositionWiseFeedForward = PositionWiseFeedForward(inputWeights, inputBias, outputWeights, outputBias)
        val pass: FeedForwardPass = network.forward(input)
        val received: SimpleMatrix = received()
        val matrices: List<SimpleMatrix> = listOf(input, inputWeights, inputBias, outputWeights, outputBias,
            pass.input, pass.preActivation, pass.activated, pass.output, received)
        val originals: List<SimpleMatrix> = matrices.map { value: SimpleMatrix -> value.copy() }

        val gradients: FeedForwardGradients = network.backward(pass, received)
        for (gradient: SimpleMatrix in gradientMatrices(gradients)) {
            gradient[0, 0] = 100.0
        }

        for (index: Int in matrices.indices) {
            assertTrue(matrices[index].isIdentical(originals[index], 0.0))
        }
    }

    @Test
    fun `matches centered differences through the loss for input and all four parameters`() {
        val input: SimpleMatrix = input()
        val inputWeights: SimpleMatrix = inputWeights()
        val inputBias: SimpleMatrix = inputBias()
        val outputWeights: SimpleMatrix = outputWeights()
        val outputBias: SimpleMatrix = outputBias()
        val network: PositionWiseFeedForward = PositionWiseFeedForward(inputWeights, inputBias, outputWeights, outputBias)
        val targets: SimpleMatrix = matrix(doubleArrayOf(1.0, -2.0), doubleArrayOf(2.0, 1.0))
        val loss: HalfMeanSquaredError = HalfMeanSquaredError()
        val pass: FeedForwardPass = network.forward(input)
        val gradients: FeedForwardGradients = network.backward(pass, loss.backward(pass.output, targets))
        val evaluateLoss: () -> Double = { loss.compute(network.compute(input), targets) }
        val values: List<SimpleMatrix> = listOf(input, inputWeights, inputBias, outputWeights, outputBias)
        val derivatives: List<SimpleMatrix> = gradientMatrices(gradients)

        for (index: Int in values.indices) {
            assertNumericalGradient(values[index], derivatives[index], evaluateLoss)
        }
    }

    @Test
    fun `rejects incompatible received gradients and malformed forward values`() {
        val network: PositionWiseFeedForward = network()
        val pass: FeedForwardPass = network.forward(input())
        for (received: SimpleMatrix in listOf(SimpleMatrix(1, 2), SimpleMatrix(2, 3), SimpleMatrix(1, 4))) {
            assertThrows(IllegalArgumentException::class.java) { network.backward(pass, received) }
        }
        val invalidPasses: List<FeedForwardPass> = listOf(
            pass.copy(input = SimpleMatrix(2, 4)),
            pass.copy(preActivation = SimpleMatrix(2, 2)),
            pass.copy(activated = SimpleMatrix(1, 3)),
            pass.copy(output = SimpleMatrix(1, 2))
        )
        for (invalid: FeedForwardPass in invalidPasses) {
            assertThrows(IllegalArgumentException::class.java) { network.backward(invalid, received()) }
        }
    }

    @Test
    fun `another forward does not replace the values needed for an earlier backward`() {
        val network: PositionWiseFeedForward = network()
        val firstPass: FeedForwardPass = network.forward(input())
        val before: FeedForwardGradients = network.backward(firstPass, received())
        network.forward(matrix(doubleArrayOf(10.0, -20.0)))
        val after: FeedForwardGradients = network.backward(firstPass, received())

        val expected: List<SimpleMatrix> = gradientMatrices(before)
        val actual: List<SimpleMatrix> = gradientMatrices(after)
        for (index: Int in expected.indices) {
            assertMatrixEquals(expected[index], actual[index])
        }
    }

    private fun network(): PositionWiseFeedForward = PositionWiseFeedForward(inputWeights(), inputBias(), outputWeights(), outputBias())

    private fun input(): SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(-2.0, 1.0))

    private fun inputWeights(): SimpleMatrix = matrix(doubleArrayOf(1.0, -1.0, 0.5), doubleArrayOf(0.5, 1.0, -1.0))

    private fun inputBias(): SimpleMatrix = matrix(doubleArrayOf(0.25, -0.5, 1.75))

    private fun outputWeights(): SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(-1.0, 0.5), doubleArrayOf(2.0, -1.0))

    private fun outputBias(): SimpleMatrix = matrix(doubleArrayOf(0.5, -0.25))

    private fun received(): SimpleMatrix = matrix(doubleArrayOf(2.0, -1.0), doubleArrayOf(-3.0, 4.0))

    private fun gradientMatrices(gradients: FeedForwardGradients): List<SimpleMatrix> = listOf(
        gradients.inputGradient, gradients.inputWeightGradient, gradients.inputBiasGradient,
        gradients.outputWeightGradient, gradients.outputBiasGradient
    )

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
