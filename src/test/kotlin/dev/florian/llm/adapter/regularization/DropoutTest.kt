package dev.florian.llm.adapter.regularization

import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test
import kotlin.random.Random

class DropoutTest {
    @Test
    fun `evaluation and zero rate preserve values without sharing input`() {
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(2.0, 4.0)))
        for (result: SimpleMatrix in listOf(Dropout(0.5).apply(input, false), Dropout(0.0).apply(input, true))) {
            assertTrue(result.isIdentical(input, 0.0))
            result[0, 0] = 99.0
            assertEquals(2.0, input[0, 0], 0.0)
        }
    }

    @Test
    fun `training samples a new mask and rescales kept values`() {
        val draws: Iterator<Double> = listOf(0.1, 0.9, 0.8, 0.2).iterator()
        val random: Random = object : Random() {
            override fun nextBits(bitCount: Int): Int = error("Unexpected random bits")
            override fun nextDouble(): Double = draws.next()
        }
        val input: SimpleMatrix = SimpleMatrix(arrayOf(doubleArrayOf(2.0, 4.0)))
        val dropout: Dropout = Dropout(0.5, random)
        val first: SimpleMatrix = dropout.apply(input, true)
        val second: SimpleMatrix = dropout.apply(input, true)
        assertEquals(0.0, first[0, 0], 0.0)
        assertEquals(8.0, first[0, 1], 0.0)
        assertEquals(4.0, second[0, 0], 0.0)
        assertEquals(0.0, second[0, 1], 0.0)
        assertEquals(2.0, input[0, 0], 0.0)
    }

    @Test
    fun `rejects invalid probabilities`() {
        for (probability: Double in listOf(-0.1, 1.0, Double.NaN, Double.POSITIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) { Dropout(probability) }
        }
    }
}
