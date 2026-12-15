package dev.florian.llm.adapter.projection

import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.projection.QkvProjection
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class LinearQkvProjectionTest {
    @Test
    fun `projects input with three distinct weight matrices`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0))
        val projection: QkvProjection = LinearQkvProjection(
            matrix(doubleArrayOf(1.0, 2.0), doubleArrayOf(0.0, 1.0)),
            matrix(doubleArrayOf(1.0, 0.0), doubleArrayOf(3.0, 1.0)),
            matrix(doubleArrayOf(2.0), doubleArrayOf(-1.0))
        )

        val result: QkvProjectionResult = projection.project(input)

        assertMatrixEquals(matrix(doubleArrayOf(1.0, 4.0), doubleArrayOf(3.0, 10.0)), result.queries)
        assertMatrixEquals(matrix(doubleArrayOf(7.0, 2.0), doubleArrayOf(15.0, 4.0)), result.keys)
        assertMatrixEquals(matrix(doubleArrayOf(0.0), doubleArrayOf(2.0)), result.values)
    }

    @Test
    fun `supports a different sequence length with the same weights`() {
        val projection: QkvProjection = LinearQkvProjection(
            SimpleMatrix.identity(2), SimpleMatrix.identity(2),
            matrix(doubleArrayOf(2.0), doubleArrayOf(-1.0))
        )

        val result: QkvProjectionResult = projection.project(matrix(
            doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0), doubleArrayOf(1.0, 2.0)
        ))

        assertEquals(3, result.queries.numRows)
        assertEquals(3, result.keys.numRows)
        assertMatrixEquals(matrix(doubleArrayOf(0.0), doubleArrayOf(2.0), doubleArrayOf(0.0)), result.values)
    }

    @Test
    fun `rejects incompatible input dimension for each weight matrix`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0))
        val compatible: SimpleMatrix = SimpleMatrix.identity(2)
        val incompatible: SimpleMatrix = SimpleMatrix(3, 2)
        val projections: List<QkvProjection> = listOf(
            LinearQkvProjection(incompatible, compatible, compatible),
            LinearQkvProjection(compatible, incompatible, compatible),
            LinearQkvProjection(compatible, compatible, incompatible)
        )

        for (projection: QkvProjection in projections) {
            assertThrows(IllegalArgumentException::class.java) { projection.project(input) }
        }
    }

    @Test
    fun `rejects different query and key dimensions`() {
        val projection: QkvProjection = LinearQkvProjection(
            SimpleMatrix(2, 3), SimpleMatrix(2, 4), SimpleMatrix(2, 5)
        )

        assertThrows(IllegalArgumentException::class.java) {
            projection.project(matrix(doubleArrayOf(1.0, 2.0)))
        }
    }

    @Test
    fun `preserves input and weights and returns independent outputs`() {
        val input: SimpleMatrix = matrix(doubleArrayOf(1.0, 2.0))
        val weights: SimpleMatrix = SimpleMatrix.identity(2)
        val projection: QkvProjection = LinearQkvProjection(weights, weights, weights)

        val result: QkvProjectionResult = projection.project(input)

        assertMatrixEquals(matrix(doubleArrayOf(1.0, 2.0)), input)
        assertMatrixEquals(SimpleMatrix.identity(2), weights)
        result.queries.set(0, 0, 99.0)
        assertMatrixEquals(matrix(doubleArrayOf(1.0, 2.0)), input)
        assertMatrixEquals(SimpleMatrix.identity(2), weights)
        assertMatrixEquals(matrix(doubleArrayOf(1.0, 2.0)), result.keys)
        assertMatrixEquals(matrix(doubleArrayOf(1.0, 2.0)), result.values)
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
