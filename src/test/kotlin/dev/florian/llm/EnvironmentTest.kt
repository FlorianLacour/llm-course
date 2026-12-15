package dev.florian.llm

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class EnvironmentTest {
    @Test
    fun `EJML matrix multiplication is available from Kotlin`() {
        val left: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, 2.0)))
        val right: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(3.0), doubleArrayOf(4.0)))

        val result: SimpleMatrix = left.mult(right)

        assertEquals(1, result.numRows)
        assertEquals(1, result.numCols)
        assertEquals(11.0, result.get(0, 0), 1e-12)
    }
}
