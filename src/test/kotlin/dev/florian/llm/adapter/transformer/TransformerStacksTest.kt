package dev.florian.llm.adapter.transformer

import dev.florian.llm.support.TransformerFixtures
import org.ejml.simple.SimpleMatrix
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class TransformerStacksTest {
    @Test
    fun `encoder applies blocks in order`() {
        val input: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(1.0, 0.0, 2.0, -1.0), doubleArrayOf(0.0, 1.0, -1.0, 2.0))
        val first: PostNormEncoderBlock = TransformerFixtures.encoderBlock()
        val second: PostNormEncoderBlock = TransformerFixtures.encoderBlock()
        val expected: SimpleMatrix = second.forward(first.forward(input, false), false)
        assertTrue(expected.isIdentical(TransformerEncoder(listOf(first, second)).forward(input, false), 1e-12))
    }

    @Test
    fun `decoder applies blocks with the same encoder memory`() {
        val input: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(1.0, 0.0, 2.0, -1.0))
        val memory: SimpleMatrix = TransformerFixtures.matrix(doubleArrayOf(0.0, 1.0, -1.0, 2.0), doubleArrayOf(1.0, 2.0, 3.0, 4.0))
        val first: PostNormDecoderBlock = TransformerFixtures.decoderBlock()
        val second: PostNormDecoderBlock = TransformerFixtures.decoderBlock()
        val expected: SimpleMatrix = second.forward(first.forward(input, memory, false), memory, false)
        assertTrue(expected.isIdentical(TransformerDecoder(listOf(first, second)).forward(input, memory, false), 1e-12))
    }

    @Test
    fun `empty encoder stack is rejected`() {
        assertThrows(IllegalArgumentException::class.java) { TransformerEncoder(emptyList()).forward(SimpleMatrix(1, 4), false) }
    }

    @Test
    fun `empty decoder stack is rejected`() {
        assertThrows(IllegalArgumentException::class.java) { TransformerDecoder(emptyList()).forward(SimpleMatrix(1, 4), SimpleMatrix(2, 4), false) }
    }
}
