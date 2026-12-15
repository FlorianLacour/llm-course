package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.attention.MultiHeadAttention
import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.regularization.Dropout
import dev.florian.llm.port.feedforward.FeedForward
import org.ejml.simple.SimpleMatrix

class PostNormEncoderBlock(
    private val attention: MultiHeadAttention,
    private val feedForward: FeedForward,
    private val attentionNorm: LayerNorm,
    private val feedForwardNorm: LayerNorm,
    private val attentionDropout: Dropout = Dropout(0.1),
    private val feedForwardDropout: Dropout = Dropout(0.1)
) {
    fun compute(input: SimpleMatrix, training: Boolean): SimpleMatrix {
        val attentionOutput: SimpleMatrix = attention.compute(input)
        val attentionDropoutOutput: SimpleMatrix = attentionDropout.apply(attentionOutput, training)
        val attentionResidual: SimpleMatrix = input.plus(attentionDropoutOutput)
        val attentionNormalized: SimpleMatrix = attentionNorm.compute(attentionResidual)

        val feedForwardOutput: SimpleMatrix = feedForward.compute(attentionNormalized)
        val feedForwardDropoutOutput: SimpleMatrix = feedForwardDropout.apply(feedForwardOutput, training)
        val feedForwardResidual: SimpleMatrix = attentionNormalized.plus(feedForwardDropoutOutput)
        val feedForwardNormalized: SimpleMatrix = feedForwardNorm.compute(feedForwardResidual)

        return feedForwardNormalized
    }
}
