package dev.florian.llm.adapter.transformer

import dev.florian.llm.support.TransformerFixtures
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class EncoderDecoderTransformerTest {
    @Test
    fun `forward returns one vocabulary logit row per supplied decoder token`() {
        val model: EncoderDecoderTransformer = TransformerFixtures.model()
        val source: IntArray = intArrayOf(0, 1, 2)
        val target: IntArray = intArrayOf(0, 1)
        val result: SimpleMatrix = model.forward(source, target, false)
        assertEquals(2, result.numRows)
        assertEquals(3, result.numCols)
        for (row: Int in 0 until 2) {
            for (column: Int in 0 until 3) assertTrue(result[row, column].isFinite())
        }
        assertTrue(source.contentEquals(intArrayOf(0, 1, 2)))
        assertTrue(target.contentEquals(intArrayOf(0, 1)))
        val firstTokenOnly: SimpleMatrix = model.forward(source, intArrayOf(0), false)
        val differentFuture: SimpleMatrix = model.forward(source, intArrayOf(0, 2), false)
        for (column: Int in 0 until 3) {
            assertEquals(firstTokenOnly[0, column], result[0, column], 1e-10)
            assertEquals(result[0, column], differentFuture[0, column], 1e-10)
        }
        assertFalse(result.isIdentical(model.forward(intArrayOf(2, 2, 2), target, false), 1e-8))
    }

    @Test
    fun `rejects missing source or decoder prefix`() {
        assertThrows(IllegalArgumentException::class.java) { TransformerFixtures.model().forward(intArrayOf(), intArrayOf(0), false) }
        assertThrows(IllegalArgumentException::class.java) { TransformerFixtures.model().forward(intArrayOf(0), intArrayOf(), false) }
    }
}
