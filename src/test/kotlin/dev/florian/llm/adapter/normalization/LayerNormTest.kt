package dev.florian.llm.adapter.normalization

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class LayerNormTest {
    @Test
    fun `normalizes each row and applies per coordinate gamma beta`() {
        val gamma: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(2.0, 3.0)))
        val beta: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, -1.0)))
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(2.0, 4.0), doubleArrayOf(20.0, 40.0)))
        val original: SimpleMatrix = input.copy()
        val result: SimpleMatrix = LayerNorm(gamma, beta).normalize(input)
        assertEquals(2, result.numRows)
        assertEquals(2, result.numCols)
        assertEquals(1.0 - 2.0 / sqrt(1.0 + 1e-5), result[0, 0], 1e-12)
        assertEquals(-1.0 + 3.0 / sqrt(1.0 + 1e-5), result[0, 1], 1e-12)
        assertEquals(1.0 - 20.0 / sqrt(100.0 + 1e-5), result[1, 0], 1e-12)
        assertEquals(-1.0 + 30.0 / sqrt(100.0 + 1e-5), result[1, 1], 1e-12)
        assertTrue(input.isIdentical(original, 0.0))
        assertEquals(2.0, gamma[0, 0], 0.0)
        assertEquals(-1.0, beta[0, 1], 0.0)
    }

    @Test
    fun `constant input produces beta and parameters remain mutable`() {
        val gamma: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, 1.0)))
        val beta: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(0.0, 0.0)))
        val norm: LayerNorm = LayerNorm(gamma, beta)
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(4.0, 4.0)))
        beta[0, 1] = 2.0
        val result: SimpleMatrix = norm.normalize(input)
        assertEquals(0.0, result[0, 0], 0.0)
        assertEquals(2.0, result[0, 1], 0.0)
    }

    @Test
    fun `rejects invalid parameters and input dimensions`() {
        val row: SimpleMatrix = SimpleMatrix(1, 2)
        assertThrows(IllegalArgumentException::class.java) { LayerNorm(row, row, 0.0) }
        assertThrows(IllegalArgumentException::class.java) { LayerNorm(row, row, Double.NaN) }
        assertThrows(IllegalArgumentException::class.java) { LayerNorm(SimpleMatrix(2, 2), row) }
        assertThrows(IllegalArgumentException::class.java) { LayerNorm(row, SimpleMatrix(1, 3)) }
        assertThrows(IllegalArgumentException::class.java) { LayerNorm(row, row).normalize(SimpleMatrix(1, 3)) }
    }
}
