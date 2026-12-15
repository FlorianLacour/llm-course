package dev.florian.llm.adapter.position

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.ejml.simple.SimpleMatrix

class SinusoidalPositionalEncodingTest {
    @Test
    fun `position zero alternates zero and one`() {
        val result: SimpleMatrix = SinusoidalPositionalEncoding().encode(1, 6)
        assertEquals(1, result.numRows)
        assertEquals(6, result.numCols)
        for (column: Int in 0 until 6) {
            assertEquals(if (column % 2 == 0) 0.0 else 1.0, result.get(0, column), 1e-12)
        }
    }

    @Test
    fun `positions one and two use fast and slow frequency pairs`() {
        val result: SimpleMatrix = SinusoidalPositionalEncoding().encode(3, 4)
        val expected: Array<DoubleArray> = arrayOf(
            doubleArrayOf(0.8414709848078965, 0.5403023058681398, 0.009999833334166664, 0.9999500004166653),
            doubleArrayOf(0.9092974268256817, -0.4161468365471424, 0.01999866669333308, 0.9998000066665778)
        )
        assertEquals(3, result.numRows)
        assertEquals(4, result.numCols)
        for (row: Int in expected.indices) {
            for (column: Int in 0 until 4) {
                assertEquals(expected[row][column], result.get(row + 1, column), 1e-12)
            }
        }
    }

    @Test
    fun `existing positions do not depend on sequence length`() {
        val short: SimpleMatrix = SinusoidalPositionalEncoding().encode(2, 4)
        val long: SimpleMatrix = SinusoidalPositionalEncoding().encode(5, 4)
        for (row: Int in 0 until 2) {
            for (column: Int in 0 until 4) {
                assertEquals(short.get(row, column), long.get(row, column), 1e-12)
            }
        }
    }

    @Test
    fun `each sine cosine pair has unit squared norm`() {
        val result: SimpleMatrix = SinusoidalPositionalEncoding().encode(5, 8)
        for (row: Int in 0 until 5) {
            for (column: Int in 0 until 8 step 2) {
                val sine: Double = result.get(row, column)
                val cosine: Double = result.get(row, column + 1)
                assertTrue(sine.isFinite() && cosine.isFinite())
                assertEquals(1.0, sine * sine + cosine * cosine, 1e-12)
            }
        }
    }

    @Test
    fun `rejects negative length and non positive or odd dimension`() {
        for ((length: Int, dimension: Int) in listOf(-1 to 4, 2 to 0, 2 to -2, 2 to 3)) {
            assertThrows(IllegalArgumentException::class.java) {
                SinusoidalPositionalEncoding().encode(length, dimension)
            }
        }
    }

    @Test
    fun `empty sequence preserves embedding dimension`() {
        val result: SimpleMatrix = SinusoidalPositionalEncoding().encode(0, 4)
        assertEquals(0, result.numRows)
        assertEquals(4, result.numCols)
    }
}
