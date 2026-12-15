package dev.florian.llm.adapter.embedding

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class EmbeddingTableTest {
    @Test
    fun `lookup preserves token order and repetitions`() {
        val table: SimpleMatrix = exampleTable()

        val result: SimpleMatrix = EmbeddingTable(table).lookup(intArrayOf(1, 0, 1))

        assertEquals(3, result.numRows)
        assertEquals(2, result.numCols)
        assertEquals(0.0, result.get(0, 0), 1e-12)
        assertEquals(2.0, result.get(0, 1), 1e-12)
        assertEquals(1.0, result.get(1, 0), 1e-12)
        assertEquals(0.0, result.get(1, 1), 1e-12)
        assertEquals(0.0, result.get(2, 0), 1e-12)
        assertEquals(2.0, result.get(2, 1), 1e-12)
    }

    @Test
    fun `lookup matches one hot multiplication`() {
        val table: SimpleMatrix = exampleTable()
        val oneHot: SimpleMatrix = SimpleMatrix(arrayOf(
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0)
        ))
        val expected: SimpleMatrix = oneHot.mult(table)

        val result: SimpleMatrix = EmbeddingTable(table).lookup(intArrayOf(1, 0, 1))

        assertEquals(expected.numRows, result.numRows)
        assertEquals(expected.numCols, result.numCols)
        for (row: Int in 0 until expected.numRows) {
            for (column: Int in 0 until expected.numCols) {
                assertEquals(expected.get(row, column), result.get(row, column), 1e-12)
            }
        }
    }

    @Test
    fun `lookup rejects token ids outside the vocabulary`() {
        val table: SimpleMatrix = exampleTable()

        assertThrows(IllegalArgumentException::class.java) {
            EmbeddingTable(table).lookup(intArrayOf(-1))
        }
        assertThrows(IllegalArgumentException::class.java) {
            EmbeddingTable(table).lookup(intArrayOf(3))
        }
    }

    @Test
    fun `empty sequence produces zero rows with the embedding dimension`() {
        val result: SimpleMatrix = EmbeddingTable(exampleTable()).lookup(intArrayOf())

        assertEquals(0, result.numRows)
        assertEquals(2, result.numCols)
    }

    private fun exampleTable(): SimpleMatrix = SimpleMatrix(arrayOf(
        doubleArrayOf(1.0, 0.0),
        doubleArrayOf(0.0, 2.0),
        doubleArrayOf(3.0, 1.0)
    ))
}
