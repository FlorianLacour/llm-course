package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class RowWiseSoftmaxTest {
    @Test
    fun `normalizes each row independently without changing input`() {
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(0.0, 0.0), doubleArrayOf(0.0, kotlin.math.ln(3.0))))
        val original: SimpleMatrix = input.copy()
        val result: SimpleMatrix = RowWiseSoftmax().compute(input)
        assertEquals(2, result.numRows)
        assertEquals(2, result.numCols)
        assertEquals(0.5, result.get(0, 0), 1e-12)
        assertEquals(0.5, result.get(0, 1), 1e-12)
        assertEquals(0.25, result.get(1, 0), 1e-12)
        assertEquals(0.75, result.get(1, 1), 1e-12)
        assertTrue(input.isIdentical(original, 0.0))
    }

    @Test
    fun `large positive and negative offsets preserve probabilities`() {
        val result: SimpleMatrix = RowWiseSoftmax().compute(SimpleMatrix(arrayOf(
            doubleArrayOf(1000.0, 1001.0), doubleArrayOf(-1000.0, -999.0)
        )))
        for (row: Int in 0 until 2) {
            assertEquals(0.2689414213699951, result.get(row, 0), 1e-12)
            assertEquals(0.7310585786300049, result.get(row, 1), 1e-12)
            assertEquals(1.0, result.get(row, 0) + result.get(row, 1), 1e-12)
        }
    }

    @Test
    fun `single column has probability one`() {
        val result: SimpleMatrix = RowWiseSoftmax().compute(SimpleMatrix(arrayOf(doubleArrayOf(42.0))))
        assertEquals(1.0, result.get(0, 0), 1e-12)
    }

    @Test
    fun `rejects empty columns invalid scores and fully masked rows`() {
        assertThrows(IllegalArgumentException::class.java) { RowWiseSoftmax().compute(SimpleMatrix(1, 0)) }
        for (score: Double in listOf(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) {
                RowWiseSoftmax().compute(SimpleMatrix(arrayOf(doubleArrayOf(score))))
            }
        }
    }
}
