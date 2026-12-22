package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.position.PositionalEmbedding
import dev.florian.llm.adapter.projection.VocabularyProjection
import dev.florian.llm.port.embedding.EmbeddingLookup
import org.ejml.simple.SimpleMatrix

class EncoderDecoderTransformer(
    private val sourceEmbeddings: EmbeddingLookup,
    private val targetEmbeddings: EmbeddingLookup,
    private val positions: PositionalEmbedding,
    private val encoder: TransformerEncoder,
    private val decoder: TransformerDecoder,
    private val vocabularyProjection: VocabularyProjection
) {
    fun forward(sourceTokenIds: IntArray, decoderInputTokenIds: IntArray, training: Boolean): SimpleMatrix {
        require(sourceTokenIds.isNotEmpty()) { "Source sequence must not be empty" }
        require(decoderInputTokenIds.isNotEmpty()) { "Decoder input sequence must not be empty" }

        val sourceEmbeddingsMatrix: SimpleMatrix = sourceEmbeddings.lookup(sourceTokenIds)
        val sourcePositioned: SimpleMatrix = positions.addPositionalEncoding(sourceEmbeddingsMatrix)

        val memory: SimpleMatrix = encoder.forward(sourcePositioned, training)
        val targetEmbeddingsMatrix: SimpleMatrix = targetEmbeddings.lookup(decoderInputTokenIds)
        val targetPositioned: SimpleMatrix = positions.addPositionalEncoding(targetEmbeddingsMatrix)

        val decoderOutput: SimpleMatrix = decoder.forward(targetPositioned, memory, training)
        return vocabularyProjection.projectToLogits(decoderOutput)

    }
}
