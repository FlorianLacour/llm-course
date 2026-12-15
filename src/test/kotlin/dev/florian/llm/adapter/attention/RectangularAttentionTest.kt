package dev.florian.llm.adapter.attention

import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.model.attention.AttentionResult
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class RectangularAttentionTest {
    @Test
    fun `one query mixes two source values`() {
        val result: AttentionResult = ScaledDotProductAttention().compute(QkvProjectionResult(
            SimpleMatrix(arrayOf(doubleArrayOf(1.0))),
            SimpleMatrix(arrayOf(doubleArrayOf(0.0), doubleArrayOf(kotlin.math.ln(3.0)))),
            SimpleMatrix(arrayOf(doubleArrayOf(2.0), doubleArrayOf(6.0)))
        ), null)
        assertEquals(1, result.weights.numRows)
        assertEquals(2, result.weights.numCols)
        assertEquals(0.25, result.weights[0, 0], 1e-12)
        assertEquals(0.75, result.weights[0, 1], 1e-12)
        assertEquals(5.0, result.output[0, 0], 1e-12)
    }

    @Test
    fun `causal mask removes future contribution and preserves mask`() {
        val mask: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(0.0, Double.NEGATIVE_INFINITY), doubleArrayOf(0.0, 0.0)))
        val result: AttentionResult = ScaledDotProductAttention().compute(QkvProjectionResult(
            SimpleMatrix(2, 1), SimpleMatrix(2, 1),
            SimpleMatrix(arrayOf(doubleArrayOf(2.0), doubleArrayOf(100.0)))
        ), mask)
        assertEquals(0.0, result.weights[0, 1], 0.0)
        assertEquals(0.0, result.scaledScores[0, 1], 0.0)
        assertEquals(2.0, result.output[0, 0], 1e-12)
        assertEquals(51.0, result.output[1, 0], 1e-12)
        assertTrue(mask[0, 1] == Double.NEGATIVE_INFINITY)
    }

    @Test
    fun `legacy call delegates to the same unmasked rectangular calculation`() {
        val qkv: QkvProjectionResult = QkvProjectionResult(
            SimpleMatrix(1, 2), SimpleMatrix(3, 2),
            SimpleMatrix(arrayOf(doubleArrayOf(2.0), doubleArrayOf(4.0), doubleArrayOf(6.0)))
        )
        val attention: ScaledDotProductAttention = ScaledDotProductAttention()
        val result: AttentionResult = attention.compute(qkv)
        assertEquals(4.0, result.output[0, 0], 1e-12)
        assertTrue(result.output.isIdentical(attention.compute(qkv, null).output, 0.0))
    }

    @Test
    fun `rejects invalid mask entries and fully masked rows`() {
        val qkv: QkvProjectionResult = QkvProjectionResult(SimpleMatrix(1, 1), SimpleMatrix(1, 1), SimpleMatrix(1, 1))
        for (entry: Double in listOf(1.0, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) {
                ScaledDotProductAttention().compute(qkv, SimpleMatrix(arrayOf(doubleArrayOf(entry))))
            }
        }
    }

    @Test
    fun `rejects invalid key value rows mask shape and key dimensions`() {
        val attention: ScaledDotProductAttention = ScaledDotProductAttention()
        assertThrows(IllegalArgumentException::class.java) {
            attention.compute(QkvProjectionResult(SimpleMatrix(1, 2), SimpleMatrix(3, 2), SimpleMatrix(2, 1)), null)
        }
        assertThrows(IllegalArgumentException::class.java) {
            attention.compute(QkvProjectionResult(SimpleMatrix(1, 2), SimpleMatrix(3, 2), SimpleMatrix(3, 1)), SimpleMatrix(3, 3))
        }
        assertThrows(IllegalArgumentException::class.java) {
            attention.compute(QkvProjectionResult(SimpleMatrix(1, 2), SimpleMatrix(3, 3), SimpleMatrix(3, 1)), null)
        }
    }
}
