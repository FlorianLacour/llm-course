package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class MaskedSoftmaxTest {
    @Test
    fun `masked entries receive zero and remaining entries normalize stably`() {
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1000.0, Double.NEGATIVE_INFINITY, 1001.0)))
        val result: SimpleMatrix = RowWiseSoftmax().compute(input)
        assertEquals(0.2689414213699951, result[0, 0], 1e-12)
        assertEquals(0.0, result[0, 1], 0.0)
        assertEquals(0.7310585786300049, result[0, 2], 1e-12)
        assertEquals(1000.0, input[0, 0], 0.0)
    }

    @Test
    fun `rejects fully masked rows nan positive infinity and empty columns`() {
        val invalid: List<SimpleMatrix> = listOf(
            SimpleMatrix(arrayOf(doubleArrayOf(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY))),
            SimpleMatrix(arrayOf(doubleArrayOf(0.0, Double.NaN))),
            SimpleMatrix(arrayOf(doubleArrayOf(0.0, Double.POSITIVE_INFINITY))), SimpleMatrix(1, 0)
        )
        for (input: SimpleMatrix in invalid) {
            assertThrows(IllegalArgumentException::class.java) { RowWiseSoftmax().compute(input) }
        }
    }
}
