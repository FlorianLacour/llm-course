package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.regularization.Dropout
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.sqrt
import kotlin.random.Random

class PostNormResidualTest {
    @Test
    fun `dropout affects transformation only before residual and normalization`() {
        val draws: Iterator<Double> = listOf(0.1, 0.9).iterator()
        val random: Random = object : Random() {
            override fun nextBits(bitCount: Int): Int = error("Unexpected random bits")
            override fun nextDouble(): Double = draws.next()
        }
        val input: SimpleMatrix = row(1.0, 3.0)
        val transformed: SimpleMatrix = row(4.0, 2.0)
        val residual: PostNormResidual = PostNormResidual(
            LayerNorm(row(1.0, 1.0), row(0.0, 0.0)), Dropout(0.5, random)
        )
        val evaluation: SimpleMatrix = residual.addAndNorm(input, transformed, false)
        assertEquals(0.0, evaluation[0, 0], 0.0)
        assertEquals(0.0, evaluation[0, 1], 0.0)
        val training: SimpleMatrix = residual.addAndNorm(input, transformed, true)
        assertEquals(-3.0 / sqrt(9.0 + 1e-5), training[0, 0], 1e-12)
        assertEquals(3.0 / sqrt(9.0 + 1e-5), training[0, 1], 1e-12)
        assertTrue(input.isIdentical(row(1.0, 3.0), 0.0))
        assertTrue(transformed.isIdentical(row(4.0, 2.0), 0.0))
    }

    private fun row(first: Double, second: Double): SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(first, second)))
}
