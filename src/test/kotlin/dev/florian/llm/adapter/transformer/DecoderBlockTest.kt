package dev.florian.llm.adapter.transformer

import dev.florian.llm.support.TransformerFixtures
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class DecoderBlockTest {
    @Test
    fun `decoder preserves causal prefix and reads memory of a different length`() {
        val input: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(1.0, 0.0, 2.0, -1.0), doubleArrayOf(0.0, 1.0, -1.0, 2.0))
        val original: SimpleMatrix = input.copy()
        val memory: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(1.0, 3.0, 0.0, -1.0), doubleArrayOf(-2.0, 0.0, 1.0, 4.0), doubleArrayOf(0.0, 2.0, 3.0, -1.0))
        val saved: SimpleMatrix = memory.copy()
        val block: PostNormDecoderBlock = TransformerFixtures.decoderBlock()
        val first: SimpleMatrix = block.forward(input, memory, false)
        val changed: SimpleMatrix = input.copy()
        changed[1, 0] = 30.0
        val second: SimpleMatrix = block.forward(changed, memory, false)
        assertEquals(2, first.numRows)
        assertEquals(4, first.numCols)
        for (column: Int in 0 until 4) assertEquals(first[0, column], second[0, column], 1e-12)
        val otherMemory: SimpleMatrix = memory.copy()
        otherMemory[0, 1] = -20.0
        assertFalse(first.isIdentical(block.forward(input, otherMemory, false), 1e-8))
        assertTrue(input.isIdentical(original, 0.0))
        assertTrue(memory.isIdentical(saved, 0.0))
    }
}
