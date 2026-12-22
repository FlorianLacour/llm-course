package dev.florian.llm.adapter.position

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class PositionalEmbeddingTest {
    @Test
    fun `adds positions without modifying input and distinguishes repeated tokens`() {
        val embeddings: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, 2.0), doubleArrayOf(1.0, 2.0)))
        val original: SimpleMatrix = embeddings.copy()

        val result: SimpleMatrix = PositionalEmbedding().addPositionalEncoding(embeddings)

        assertEquals(2, result.numRows)
        assertEquals(2, result.numCols)
        assertEquals(1.0, result.get(0, 0), 1e-12)
        assertEquals(3.0, result.get(0, 1), 1e-12)
        assertEquals(1.8414709848078965, result.get(1, 0), 1e-12)
        assertEquals(2.5403023058681398, result.get(1, 1), 1e-12)
        assertTrue(embeddings.isIdentical(original, 0.0))
        result.set(0, 0, 99.0)
        assertTrue(embeddings.isIdentical(original, 0.0))
    }
}
