package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.attention.MultiHeadAttention
import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.regularization.Dropout
import dev.florian.llm.port.feedforward.FeedForward
import org.ejml.simple.SimpleMatrix

class PostNormEncoderBlock(
    private val attention: MultiHeadAttention,
    private val feedForward: FeedForward,
    attentionNorm: LayerNorm,
    feedForwardNorm: LayerNorm,
    attentionDropout: Dropout = Dropout(0.1),
    feedForwardDropout: Dropout = Dropout(0.1)
) {
    private val attentionResidual: PostNormResidual = PostNormResidual(attentionNorm, attentionDropout)
    private val feedForwardResidual: PostNormResidual = PostNormResidual(feedForwardNorm, feedForwardDropout)

    fun forward(input: SimpleMatrix, training: Boolean): SimpleMatrix {
        val attentionOutput: SimpleMatrix = attention.compute(input)
        val attentionNormalized: SimpleMatrix = attentionResidual.addAndNorm(input, attentionOutput, training)

        val feedForwardOutput: SimpleMatrix = feedForward.compute(attentionNormalized)
        return feedForwardResidual.addAndNorm(attentionNormalized, feedForwardOutput, training)
    }
}
