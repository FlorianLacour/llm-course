package dev.florian.llm.support

import dev.florian.llm.adapter.attention.*
import dev.florian.llm.adapter.embedding.EmbeddingTable
import dev.florian.llm.adapter.feedforward.PositionWiseFeedForward
import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.position.PositionalEmbedding
import dev.florian.llm.adapter.projection.*
import dev.florian.llm.adapter.transformer.*
import org.ejml.simple.SimpleMatrix

object TransformerFixtures {
    fun matrix(vararg rows: DoubleArray): SimpleMatrix = SimpleMatrix(arrayOf(*rows))

    fun selfAttention(): MultiHeadAttention = MultiHeadAttention(
        listOf(AttentionHead(LinearQkvProjection(SimpleMatrix.identity(4), SimpleMatrix.identity(4), SimpleMatrix.identity(4)))),
        SimpleMatrix.identity(4)
    )

    fun crossAttention(): MultiHeadAttention = MultiHeadAttention(
        listOf(CrossAttentionHead(LinearCrossAttentionProjection(SimpleMatrix.identity(4), SimpleMatrix.identity(4), SimpleMatrix.identity(4)))),
        SimpleMatrix.identity(4)
    )

    fun encoderBlock(): PostNormEncoderBlock = PostNormEncoderBlock(selfAttention(), ffn(), norm(), norm())

    fun decoderBlock(): PostNormDecoderBlock = PostNormDecoderBlock(selfAttention(), crossAttention(), ffn(), norm(), norm(), norm())

    fun model(): EncoderDecoderTransformer {
        val weights: SimpleMatrix = matrix(
            doubleArrayOf(1.0, 0.0, 2.0, -1.0), doubleArrayOf(0.0, 1.0, -1.0, 2.0), doubleArrayOf(2.0, -1.0, 0.0, 1.0)
        )
        return EncoderDecoderTransformer(
            EmbeddingTable(weights), EmbeddingTable(weights.copy()), PositionalEmbedding(),
            TransformerEncoder(listOf(encoderBlock())), TransformerDecoder(listOf(decoderBlock())),
            VocabularyProjection(matrix(doubleArrayOf(1.0, 0.0, -1.0), doubleArrayOf(0.0, 1.0, 0.0), doubleArrayOf(1.0, 1.0, 0.0), doubleArrayOf(0.0, -1.0, 1.0)), SimpleMatrix(1, 3))
        )
    }

    private fun norm(): LayerNorm = LayerNorm(matrix(doubleArrayOf(1.0, 1.0, 1.0, 1.0)), SimpleMatrix(1, 4))

    private fun ffn(): PositionWiseFeedForward = PositionWiseFeedForward(SimpleMatrix.identity(4), SimpleMatrix(1, 4), SimpleMatrix.identity(4), SimpleMatrix(1, 4))
}
