package dev.florian.llm.adapter.autograd

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotSame
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class ScalarTest {
    @Test
    fun `leaves preserve their values and start with zero gradients`() {
        val first: Scalar = Scalar(2.0)
        val second: Scalar = Scalar(2.0)

        assertEquals(2.0, first.value, 0.0)
        assertEquals(0.0, first.gradient, 0.0)
        assertEquals(0.0, second.gradient, 0.0)
        assertNotSame(first, second)
    }

    @Test
    fun `rejects non finite values and backward seeds`() {
        for (invalid: Double in listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) { Scalar(invalid) }
            assertThrows(IllegalArgumentException::class.java) { Scalar(1.0).backward(invalid) }
        }
    }

    @Test
    fun `addition records the forward result and propagates unit gradients`() {
        val left: Scalar = Scalar(2.0)
        val right: Scalar = Scalar(-3.0)
        val output: Scalar = left.add(right)

        assertEquals(-1.0, output.value, 0.0)
        assertEquals(0.0, left.gradient, 0.0)
        assertEquals(0.0, right.gradient, 0.0)
        output.backward()

        assertEquals(1.0, output.gradient, 0.0)
        assertEquals(1.0, left.gradient, 0.0)
        assertEquals(1.0, right.gradient, 0.0)
    }

    @Test
    fun `addition propagates a negative received gradient`() {
        val left: Scalar = Scalar(2.0)
        val right: Scalar = Scalar(3.0)

        left.add(right).backward(-2.5)

        assertEquals(-2.5, left.gradient, 0.0)
        assertEquals(-2.5, right.gradient, 0.0)
    }

    @Test
    fun `multiplication propagates derivatives with respect to each operand`() {
        val left: Scalar = Scalar(3.0)
        val right: Scalar = Scalar(2.0)
        val output: Scalar = left.multiply(right)

        assertEquals(6.0, output.value, 0.0)
        output.backward()

        assertEquals(2.0, left.gradient, 0.0)
        assertEquals(3.0, right.gradient, 0.0)
        assertEquals(3.0, left.value, 0.0)
        assertEquals(2.0, right.value, 0.0)
        assertEquals(6.0, output.value, 0.0)
    }

    @Test
    fun `multiplication scales both local derivatives by the received gradient`() {
        val left: Scalar = Scalar(3.0)
        val right: Scalar = Scalar(2.0)

        left.multiply(right).backward(4.0)

        assertEquals(8.0, left.gradient, 0.0)
        assertEquals(12.0, right.gradient, 0.0)
    }

    @Test
    fun `active relu preserves negative received gradients`() {
        val input: Scalar = Scalar(3.0)
        val output: Scalar = input.relu()

        assertEquals(3.0, output.value, 0.0)
        output.backward(-4.0)

        assertEquals(-4.0, input.gradient, 0.0)
    }

    @Test
    fun `inactive relu and signed zeros block gradients`() {
        for (value: Double in listOf(-2.0, 0.0, -0.0)) {
            val input: Scalar = Scalar(value)
            val output: Scalar = input.relu()

            assertEquals(0.0, output.value, 0.0)
            output.backward(-4.0)

            assertEquals(0.0, input.gradient, 0.0)
        }
    }

    @Test
    fun `addition accumulates both contributions when its operands are the same node`() {
        val input: Scalar = Scalar(3.0)
        val output: Scalar = input.add(input)

        assertEquals(6.0, output.value, 0.0)
        output.backward()

        assertEquals(2.0, input.gradient, 0.0)
    }

    @Test
    fun `square accumulates both multiplication contributions for a shared operand`() {
        val input: Scalar = Scalar(3.0)
        val output: Scalar = input.multiply(input)

        assertEquals(9.0, output.value, 0.0)
        output.backward()

        assertEquals(6.0, input.gradient, 0.0)
    }

    @Test
    fun `shared intermediate receives all branches before propagating to its parent`() {
        val weight: Scalar = Scalar(1.0)
        val hidden: Scalar = weight.multiply(Scalar(2.0))
        val left: Scalar = hidden.multiply(Scalar(3.0))
        val right: Scalar = hidden.multiply(Scalar(4.0))
        val output: Scalar = left.add(right)

        assertEquals(14.0, output.value, 0.0)
        output.backward()

        assertEquals(7.0, hidden.gradient, 0.0)
        assertEquals(14.0, weight.gradient, 0.0)
    }

    @Test
    fun `equal valued nodes remain independent graph variables`() {
        val first: Scalar = Scalar(2.0)
        val second: Scalar = Scalar(2.0)
        val output: Scalar = first.multiply(first).add(second)

        output.backward()

        assertEquals(4.0, first.gradient, 0.0)
        assertEquals(1.0, second.gradient, 0.0)
    }

    @Test
    fun `composes two layers relu and quadratic loss from the lesson`() {
        val input: Scalar = Scalar(2.0)
        val firstWeight: Scalar = Scalar(3.0)
        val secondWeight: Scalar = Scalar(2.0)
        val hidden: Scalar = firstWeight.multiply(input).relu()
        val prediction: Scalar = secondWeight.multiply(hidden)
        val error: Scalar = prediction.add(Scalar(-10.0))
        val loss: Scalar = error.multiply(error).multiply(Scalar(0.5))

        assertEquals(2.0, loss.value, 0.0)
        loss.backward()

        assertEquals(8.0, firstWeight.gradient, 0.0)
        assertEquals(12.0, secondWeight.gradient, 0.0)
        assertEquals(12.0, input.gradient, 0.0)
        assertEquals(4.0, hidden.gradient, 0.0)
    }

    @Test
    fun `matches centered differences for shared branches in both relu regions`() {
        for (firstValue: Double in listOf(1.5, -1.5)) {
            val secondValue: Double = 2.0
            val biasValue: Double = -0.5
            val first: Scalar = Scalar(firstValue)
            val second: Scalar = Scalar(secondValue)
            val bias: Scalar = Scalar(biasValue)
            val product: Scalar = first.multiply(second)
            val activated: Scalar = product.add(bias).relu()
            val output: Scalar = activated.multiply(activated).multiply(Scalar(0.5)).add(product)
            val epsilon: Double = 1e-6

            assertEquals(evaluate(firstValue, secondValue, biasValue), output.value, 1e-12)
            output.backward()

            val firstNumerical: Double = (evaluate(firstValue + epsilon, secondValue, biasValue)
                - evaluate(firstValue - epsilon, secondValue, biasValue)) / (2.0 * epsilon)
            val secondNumerical: Double = (evaluate(firstValue, secondValue + epsilon, biasValue)
                - evaluate(firstValue, secondValue - epsilon, biasValue)) / (2.0 * epsilon)
            val biasNumerical: Double = (evaluate(firstValue, secondValue, biasValue + epsilon)
                - evaluate(firstValue, secondValue, biasValue - epsilon)) / (2.0 * epsilon)
            assertEquals(firstNumerical, first.gradient, 1e-8)
            assertEquals(secondNumerical, second.gradient, 1e-8)
            assertEquals(biasNumerical, bias.gradient, 1e-8)
        }
    }

    @Test
    fun `each backward resets reachable leaf and intermediate gradients before seeding`() {
        val input: Scalar = Scalar(3.0)
        val squared: Scalar = input.multiply(input)
        val output: Scalar = squared.multiply(squared)

        output.backward()
        assertEquals(108.0, input.gradient, 0.0)
        assertEquals(18.0, squared.gradient, 0.0)

        output.backward()
        assertEquals(108.0, input.gradient, 0.0)
        assertEquals(18.0, squared.gradient, 0.0)

        output.backward(0.5)
        assertEquals(54.0, input.gradient, 0.0)
        assertEquals(9.0, squared.gradient, 0.0)
        assertEquals(0.5, output.gradient, 0.0)

        output.backward(0.0)
        assertEquals(0.0, input.gradient, 0.0)
        assertEquals(0.0, squared.gradient, 0.0)
        assertEquals(0.0, output.gradient, 0.0)
    }

    @Test
    fun `backward only visits ancestors of the selected output`() {
        val first: Scalar = Scalar(2.0)
        val second: Scalar = Scalar(3.0)
        val unrelated: Scalar = Scalar(4.0)
        val otherOutput: Scalar = unrelated.multiply(unrelated)
        val output: Scalar = first.multiply(second)

        output.backward()

        assertEquals(3.0, first.gradient, 0.0)
        assertEquals(2.0, second.gradient, 0.0)
        assertEquals(0.0, unrelated.gradient, 0.0)
        assertEquals(0.0, otherOutput.gradient, 0.0)
    }

    private fun evaluate(first: Double, second: Double, bias: Double): Double {
        val product: Double = first * second
        val activated: Double = maxOf(0.0, product + bias)
        return 0.5 * activated * activated + product
    }
}
