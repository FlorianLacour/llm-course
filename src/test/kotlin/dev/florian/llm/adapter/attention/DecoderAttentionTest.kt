package dev.florian.llm.adapter.attention

import dev.florian.llm.adapter.projection.LinearCrossAttentionProjection
import dev.florian.llm.support.TransformerFixtures
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class DecoderAttentionTest {
    @Test
    fun `masked multi head attention cannot read future values`() {
        val input: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(1.0, 0.0, 2.0, -1.0), doubleArrayOf(0.0, 1.0, -1.0, 2.0))
        val changed: SimpleMatrix = input.copy()
        changed[1, 0] = 100.0
        val mask: SimpleMatrix = CausalMask().create(2)
        val attention: MultiHeadAttention = TransformerFixtures.selfAttention()
        val first: SimpleMatrix = attention.compute(input, mask)
        val second: SimpleMatrix = attention.compute(changed, mask)
        for (column: Int in 0 until 4) {
            assertEquals(input[0, column], first[0, column], 1e-12)
            assertEquals(first[0, column], second[0, column], 1e-12)
        }
    }

    @Test
    fun `cross head attends encoder memory`() {
        val query: SimpleMatrix = SimpleMatrix(1, 2)
        val memory: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 4.0))
        val projection: LinearCrossAttentionProjection = LinearCrossAttentionProjection(SimpleMatrix.identity(2), SimpleMatrix.identity(2), SimpleMatrix.identity(2))
        val head: CrossAttentionHead = CrossAttentionHead(projection)
        val result: SimpleMatrix = head.compute(query, memory, null)
        assertEquals(1.0, result[0, 0], 1e-12)
        assertEquals(2.0, result[0, 1], 1e-12)
    }

    @Test
    fun `cross heads concatenate before output projection`() {
        val query: SimpleMatrix = SimpleMatrix(1, 2)
        val memory: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(2.0, 0.0), doubleArrayOf(0.0, 4.0))
        val projection: LinearCrossAttentionProjection = LinearCrossAttentionProjection(SimpleMatrix.identity(2), SimpleMatrix.identity(2), SimpleMatrix.identity(2))
        val head: CrossAttentionHead = CrossAttentionHead(projection)
        val original: SimpleMatrix = memory.copy()
        val multi: SimpleMatrix = MultiHeadAttention(listOf(head, head), SimpleMatrix.identity(4)).compute(query, memory, null)
        assertEquals(1, multi.numRows)
        assertEquals(4, multi.numCols)
        assertEquals(1.0, multi[0, 2], 1e-12)
        assertEquals(2.0, multi[0, 3], 1e-12)
        assertTrue(memory.isIdentical(original, 0.0))
    }

    @Test
    fun `rejects no cross heads and incompatible output weights`() {
        assertThrows(IllegalArgumentException::class.java) {
            MultiHeadAttention(emptyList(), SimpleMatrix(1, 4)).compute(SimpleMatrix(1, 4), SimpleMatrix(3, 4), null)
        }
        val head: CrossAttentionHead = CrossAttentionHead(LinearCrossAttentionProjection(SimpleMatrix.identity(2), SimpleMatrix.identity(2), SimpleMatrix.identity(2)))
        assertThrows(IllegalArgumentException::class.java) {
            MultiHeadAttention(listOf(head), SimpleMatrix(3, 2)).compute(SimpleMatrix(1, 2), SimpleMatrix(3, 2), null)
        }
    }
}
