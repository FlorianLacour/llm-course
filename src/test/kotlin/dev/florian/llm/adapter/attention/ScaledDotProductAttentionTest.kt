package dev.florian.llm.adapter.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.model.projection.QkvProjectionResult
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class ScaledDotProductAttentionTest {
    @Test
    fun `scales scores by square root of key dimension and mixes values`() {
        val queries: SimpleMatrix = matrix(doubleArrayOf(2.0, 0.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 0.0, 0.0))
        val keys: SimpleMatrix = matrix(doubleArrayOf(0.0, 0.0, 0.0, 0.0), doubleArrayOf(kotlin.math.ln(3.0), 0.0, 0.0, 0.0))
        val values: SimpleMatrix = matrix(doubleArrayOf(2.0), doubleArrayOf(6.0))
        val inputs: List<SimpleMatrix> = listOf(queries, keys, values)
        val originals: List<SimpleMatrix> = inputs.map { it.copy() }

        val result: AttentionResult = ScaledDotProductAttention().compute(QkvProjectionResult(queries, keys, values))

        assertMatrixEquals(matrix(doubleArrayOf(0.0, kotlin.math.ln(3.0)), doubleArrayOf(0.0, 0.0)), result.scaledScores)
        assertMatrixEquals(matrix(doubleArrayOf(0.25, 0.75), doubleArrayOf(0.5, 0.5)), result.weights)
        assertMatrixEquals(matrix(doubleArrayOf(5.0), doubleArrayOf(4.0)), result.output)
        for (index: Int in inputs.indices) {
            assertTrue(inputs[index].isIdentical(originals[index], 0.0))
        }
    }

    @Test
    fun `changing values preserves scores and attention weights`() {
        val query: SimpleMatrix = SimpleMatrix.identity(2)
        val key: SimpleMatrix = SimpleMatrix.identity(2)
        val attention: ScaledDotProductAttention = ScaledDotProductAttention()
        val first: AttentionResult = attention.compute(QkvProjectionResult(query, key, SimpleMatrix(2, 1)))
        val second: AttentionResult = attention.compute(QkvProjectionResult(query, key, matrix(doubleArrayOf(1.0), doubleArrayOf(1.0))))
        assertMatrixEquals(first.scaledScores, second.scaledScores)
        assertMatrixEquals(first.weights, second.weights)
        assertMatrixEquals(matrix(doubleArrayOf(0.0), doubleArrayOf(0.0)), first.output)
        assertMatrixEquals(matrix(doubleArrayOf(1.0), doubleArrayOf(1.0)), second.output)
    }

    @Test
    fun `rejects incompatible self attention shapes and zero key dimension`() {
        val invalid: List<QkvProjectionResult> = listOf(
            QkvProjectionResult(SimpleMatrix(2, 3), SimpleMatrix(2, 4), SimpleMatrix(2, 1)),
            QkvProjectionResult(SimpleMatrix(3, 2), SimpleMatrix(2, 2), SimpleMatrix(2, 1)),
            QkvProjectionResult(SimpleMatrix(2, 2), SimpleMatrix(2, 2), SimpleMatrix(3, 1)),
            QkvProjectionResult(SimpleMatrix(2, 0), SimpleMatrix(2, 0), SimpleMatrix(2, 1))
        )
        for (qkv: QkvProjectionResult in invalid) {
            assertThrows(IllegalArgumentException::class.java) { ScaledDotProductAttention().compute(qkv) }
        }
    }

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
