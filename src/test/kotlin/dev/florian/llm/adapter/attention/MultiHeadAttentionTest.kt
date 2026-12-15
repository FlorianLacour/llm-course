package dev.florian.llm.adapter.attention

import dev.florian.llm.adapter.projection.LinearQkvProjection
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class MultiHeadAttentionTest {
    @Test
    fun `single head returns the attention output`() {
        val result: SimpleMatrix = head(1.0).compute(input())
        assertMatrixEquals(matrix(doubleArrayOf(2.0, 3.0), doubleArrayOf(2.0, 3.0)), result)
    }

    @Test
    fun `concatenates heads by columns in their declared order`() {
        val attention: MultiHeadAttention = MultiHeadAttention(listOf(head(1.0), head(2.0)), SimpleMatrix.identity(4))

        val result: SimpleMatrix = attention.compute(input())

        assertMatrixEquals(matrix(doubleArrayOf(2.0, 3.0, 4.0, 6.0), doubleArrayOf(2.0, 3.0, 4.0, 6.0)), result)
    }

    @Test
    fun `output projection combines coordinates from different heads`() {
        val outputWeights: SimpleMatrix = matrix(
            doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0),
            doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)
        )
        val attention: MultiHeadAttention = MultiHeadAttention(listOf(head(1.0), head(2.0)), outputWeights)

        val result: SimpleMatrix = attention.compute(input())

        assertMatrixEquals(matrix(doubleArrayOf(6.0, 9.0), doubleArrayOf(6.0, 9.0)), result)
    }

    @Test
    fun `changing one head preserves the other head contribution`() {
        val first: MultiHeadAttention = MultiHeadAttention(listOf(head(1.0), head(2.0)), SimpleMatrix.identity(4))
        val second: MultiHeadAttention = MultiHeadAttention(listOf(head(3.0), head(2.0)), SimpleMatrix.identity(4))

        val before: SimpleMatrix = first.compute(input())
        val after: SimpleMatrix = second.compute(input())

        assertMatrixEquals(matrix(doubleArrayOf(6.0, 9.0, 4.0, 6.0), doubleArrayOf(6.0, 9.0, 4.0, 6.0)), after)
        for (row: Int in 0 until 2) {
            assertEquals(before.get(row, 2), after.get(row, 2), 1e-12)
            assertEquals(before.get(row, 3), after.get(row, 3), 1e-12)
        }
    }

    @Test
    fun `rejects no heads and incompatible output projection`() {
        assertThrows(IllegalArgumentException::class.java) {
            MultiHeadAttention(emptyList(), SimpleMatrix(0, 2)).compute(input())
        }
        assertThrows(IllegalArgumentException::class.java) {
            MultiHeadAttention(listOf(head(1.0), head(2.0)), SimpleMatrix(3, 2)).compute(input())
        }
    }

    @Test
    fun `preserves input and all weights`() {
        val input: SimpleMatrix = input()
        val queryWeights: SimpleMatrix = SimpleMatrix(2, 1)
        val keyWeights: SimpleMatrix = SimpleMatrix(2, 1)
        val valueWeights: SimpleMatrix = SimpleMatrix.identity(2)
        val outputWeights: SimpleMatrix = SimpleMatrix.identity(2)
        val matrices: List<SimpleMatrix> = listOf(input, queryWeights, keyWeights, valueWeights, outputWeights)
        val originals: List<SimpleMatrix> = matrices.map { it.copy() }
        val head: AttentionHead = AttentionHead(LinearQkvProjection(queryWeights, keyWeights, valueWeights))

        val result: SimpleMatrix = MultiHeadAttention(listOf(head), outputWeights).compute(input)
        result.set(0, 0, 99.0)

        for (index: Int in matrices.indices) {
            assertTrue(matrices[index].isIdentical(originals[index], 0.0))
        }
    }

    private fun input(): SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0))

    private fun head(valueScale: Double): AttentionHead = AttentionHead(LinearQkvProjection(
        SimpleMatrix(2, 1), SimpleMatrix(2, 1), SimpleMatrix.identity(2).scale(valueScale)
    ))

    private fun matrix(vararg rows: DoubleArray): SimpleMatrix = SimpleMatrix(arrayOf(*rows))

    private fun assertMatrixEquals(expected: SimpleMatrix, actual: SimpleMatrix) {
        assertEquals(expected.numRows, actual.numRows)
        assertEquals(expected.numCols, actual.numCols)
        for (row: Int in 0 until expected.numRows) {
            for (column: Int in 0 until expected.numCols) {
                assertEquals(expected.get(row, column), actual.get(row, column), 1e-12)
            }
        }
    }
}
