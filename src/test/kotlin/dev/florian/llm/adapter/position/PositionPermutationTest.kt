package dev.florian.llm.adapter.position

import dev.florian.llm.adapter.attention.ScaledDotProductAttention
import dev.florian.llm.adapter.projection.LinearQkvProjection
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Test

class PositionPermutationTest {
    @Test
    fun `attention without positions follows the input permutation`() {
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
        val permutation: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(0.0, 1.0), doubleArrayOf(1.0, 0.0)))
        assertTrue(attend(permutation.mult(input)).isIdentical(permutation.mult(attend(input)), 1e-12))
    }

    @Test
    fun `fixed positions break simple token permutation equivalence in this example`() {
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
        val permutation: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(0.0, 1.0), doubleArrayOf(1.0, 0.0)))
        val positions: PositionalEmbedding = PositionalEmbedding()
        val actual: SimpleMatrix = attend(positions.addPositionalEncoding(permutation.mult(input)))
        val permutedOriginal: SimpleMatrix = permutation.mult(attend(positions.addPositionalEncoding(input)))
        assertFalse(actual.isIdentical(permutedOriginal, 1e-6))
    }

    private fun attend(input: SimpleMatrix): SimpleMatrix {
        val projection: LinearQkvProjection = LinearQkvProjection(
            SimpleMatrix.identity(2), SimpleMatrix.identity(2), SimpleMatrix.identity(2)
        )
        return ScaledDotProductAttention().compute(projection.project(input)).output
    }
}
