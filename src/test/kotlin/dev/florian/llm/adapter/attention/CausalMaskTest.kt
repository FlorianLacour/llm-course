package dev.florian.llm.adapter.attention

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class CausalMaskTest {
    @Test
    fun `allows current and past positions only`() {
        val mask: SimpleMatrix = CausalMask().create(3)
        assertEquals(3, mask.numRows)
        assertEquals(3, mask.numCols)
        for (row: Int in 0 until 3) {
            for (column: Int in 0 until 3) {
                assertEquals(if (column <= row) 0.0 else Double.NEGATIVE_INFINITY, mask[row, column])
            }
        }
    }

    @Test
    fun `requires a non empty sequence`() {
        for (length: Int in listOf(0, -1)) {
            assertThrows(IllegalArgumentException::class.java) { CausalMask().create(length) }
        }
    }
}
