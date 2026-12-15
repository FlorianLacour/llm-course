package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.attention.AttentionHead
import dev.florian.llm.adapter.attention.MultiHeadAttention
import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.projection.LinearQkvProjection
import dev.florian.llm.port.feedforward.FeedForward
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class PostNormEncoderBlockTest {
    @Test
    fun `normalizes attention residual before FFN then normalizes second residual`() {
        val input: SimpleMatrix = row(1.0, 3.0)
        var received: SimpleMatrix? = null
        val ffn: FeedForward = object : FeedForward {
            override fun compute(input: SimpleMatrix): SimpleMatrix {
                received = input.copy()
                return row(1.0, 1.0)
            }
        }
        val block: PostNormEncoderBlock = PostNormEncoderBlock(
            attention(), ffn,
            LayerNorm(row(0.0, 0.0), row(2.0, 4.0)),
            LayerNorm(row(2.0, 3.0), row(1.0, -1.0))
        )
        val result: SimpleMatrix = block.compute(input, false)
        assertTrue(received!!.isIdentical(row(2.0, 4.0), 0.0))
        assertEquals(1.0 - 2.0 / sqrt(1.0 + 1e-5), result[0, 0], 1e-12)
        assertEquals(-1.0 + 3.0 / sqrt(1.0 + 1e-5), result[0, 1], 1e-12)
        assertTrue(input.isIdentical(row(1.0, 3.0), 0.0))
    }

    @Test
    fun `first normalization receives input plus attention output`() {
        val ffn: FeedForward = object : FeedForward {
            override fun compute(input: SimpleMatrix): SimpleMatrix {
                assertEquals(-2.0 / sqrt(4.0 + 1e-5), input[0, 0], 1e-12)
                assertEquals(2.0 / sqrt(4.0 + 1e-5), input[0, 1], 1e-12)
                return SimpleMatrix(1, 2)
            }
        }
        val norm: LayerNorm = LayerNorm(row(1.0, 1.0), row(0.0, 0.0))
        PostNormEncoderBlock(attention(), ffn, norm, norm).compute(row(1.0, 3.0), false)
    }

    private fun attention(): MultiHeadAttention = MultiHeadAttention(
        listOf(AttentionHead(LinearQkvProjection(SimpleMatrix.identity(2), SimpleMatrix.identity(2), SimpleMatrix.identity(2)))),
        SimpleMatrix.identity(2)
    )

    private fun row(first: Double, second: Double): SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(first, second)))
}
