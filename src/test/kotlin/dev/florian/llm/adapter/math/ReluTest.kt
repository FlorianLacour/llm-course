package dev.florian.llm.adapter.math

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ReluTest {
    @Test
    fun `clips negative coordinates without changing input`() {
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(-2.0, 3.0), doubleArrayOf(0.0, -1.0)))
        val original: SimpleMatrix = input.copy()
        val result: SimpleMatrix = Relu().apply(input)
        assertEquals(2, result.numRows)
        assertEquals(2, result.numCols)
        assertEquals(0.0, result.get(0, 0), 0.0)
        assertEquals(3.0, result.get(0, 1), 0.0)
        assertEquals(0.0, result.get(1, 0), 0.0)
        assertEquals(0.0, result.get(1, 1), 0.0)
        result.set(0, 0, 99.0)
        assertTrue(input.isIdentical(original, 0.0))
    }
}
