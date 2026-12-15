package dev.florian.llm.adapter.projection

import org.ejml.simple.SimpleMatrix
import dev.florian.llm.model.projection.QkvProjectionResult
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class LinearCrossAttentionProjectionTest {
    @Test
    fun `queries come from decoder and keys values from encoder with different lengths and widths`() {
        val query: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, 2.0)))
        val memory: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(3.0, 4.0, 5.0), doubleArrayOf(6.0, 7.0, 8.0)))
        val original: SimpleMatrix = memory.copy()
        val result: QkvProjectionResult = LinearCrossAttentionProjection(
            SimpleMatrix.identity(2),
            SimpleMatrix(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0), doubleArrayOf(1.0, 1.0))),
            SimpleMatrix(arrayOf(doubleArrayOf(1.0), doubleArrayOf(2.0), doubleArrayOf(0.0)))
        ).project(query, memory)
        assertEquals(1, result.queries.numRows)
        assertEquals(2, result.keys.numRows)
        assertEquals(1.0, result.queries[0, 0], 0.0)
        assertEquals(2.0, result.queries[0, 1], 0.0)
        assertEquals(8.0, result.keys[0, 0], 0.0)
        assertEquals(9.0, result.keys[0, 1], 0.0)
        assertEquals(14.0, result.keys[1, 0], 0.0)
        assertEquals(15.0, result.keys[1, 1], 0.0)
        assertEquals(11.0, result.values[0, 0], 0.0)
        assertEquals(20.0, result.values[1, 0], 0.0)
        assertTrue(memory.isIdentical(original, 0.0))
    }

    @Test
    fun `rejects incompatible projection widths`() {
        val input: SimpleMatrix = SimpleMatrix(1, 2)
        val memory: SimpleMatrix = SimpleMatrix(3, 4)
        assertThrows(IllegalArgumentException::class.java) {
            LinearCrossAttentionProjection(SimpleMatrix(2, 2), SimpleMatrix(4, 3), SimpleMatrix(4, 1)).project(input, memory)
        }
        assertThrows(IllegalArgumentException::class.java) {
            LinearCrossAttentionProjection(SimpleMatrix(3, 2), SimpleMatrix(4, 2), SimpleMatrix(4, 1)).project(input, memory)
        }
    }
}
