package dev.florian.llm.adapter.projection

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class VocabularyProjectionTest {
    @Test
    fun `returns unnormalized logits with shared bias across rows`() {
        val projection: VocabularyProjection = VocabularyProjection(
            SimpleMatrix(arrayOf(doubleArrayOf(1.0, 0.0, -1.0), doubleArrayOf(0.0, 1.0, 0.0))),
            SimpleMatrix(arrayOf(doubleArrayOf(0.5, 1.0, -0.5)))
        )
        val result: SimpleMatrix = projection.projectToLogits(SimpleMatrix(arrayOf(doubleArrayOf(2.0, 1.0), doubleArrayOf(1.0, 2.0))))
        assertEquals(2, result.numRows)
        assertEquals(3, result.numCols)
        assertEquals(2.5, result[0, 0], 0.0)
        assertEquals(2.0, result[0, 1], 0.0)
        assertEquals(-2.5, result[0, 2], 0.0)
        assertEquals(1.5, result[1, 0], 0.0)
        assertEquals(3.0, result[1, 1], 0.0)
        assertEquals(-1.5, result[1, 2], 0.0)
    }

    @Test
    fun `rejects incompatible weights or bias`() {
        assertThrows(IllegalArgumentException::class.java) {
            VocabularyProjection(SimpleMatrix(3, 2), SimpleMatrix(1, 2)).projectToLogits(SimpleMatrix(1, 2))
        }
        assertThrows(IllegalArgumentException::class.java) {
            VocabularyProjection(SimpleMatrix(2, 3), SimpleMatrix(2, 3)).projectToLogits(SimpleMatrix(1, 2))
        }
    }
}
