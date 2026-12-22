package dev.florian.llm.adapter.transformer

import dev.florian.llm.adapter.attention.CausalMask
import dev.florian.llm.adapter.attention.MultiHeadAttention
import dev.florian.llm.adapter.normalization.LayerNorm
import dev.florian.llm.adapter.regularization.Dropout
import dev.florian.llm.port.feedforward.FeedForward
import org.ejml.simple.SimpleMatrix

class PostNormDecoderBlock(
    private val selfAttention: MultiHeadAttention,
    private val crossAttention: MultiHeadAttention,
    private val feedForward: FeedForward,
    selfAttentionNorm: LayerNorm,
    crossAttentionNorm: LayerNorm,
    feedForwardNorm: LayerNorm,
    selfAttentionDropout: Dropout = Dropout(0.1),
    crossAttentionDropout: Dropout = Dropout(0.1),
    feedForwardDropout: Dropout = Dropout(0.1),
    private val causalMask: CausalMask = CausalMask()
) {
    private val selfAttentionResidual: PostNormResidual = PostNormResidual(selfAttentionNorm, selfAttentionDropout)
    private val crossAttentionResidual: PostNormResidual = PostNormResidual(crossAttentionNorm, crossAttentionDropout)
    private val feedForwardResidual: PostNormResidual = PostNormResidual(feedForwardNorm, feedForwardDropout)

    fun forward(input: SimpleMatrix, memory: SimpleMatrix, training: Boolean): SimpleMatrix {
        val selfAttentionOutput: SimpleMatrix = selfAttention.compute(input, input, causalMask.create(input.numRows))
        val selfAttentionNormalized: SimpleMatrix = selfAttentionResidual.addAndNorm(input, selfAttentionOutput, training)

        val crossAttentionOutput: SimpleMatrix = crossAttention.compute(selfAttentionNormalized, memory, null)
        val crossAttentionNormalized: SimpleMatrix = crossAttentionResidual.addAndNorm(selfAttentionNormalized, crossAttentionOutput, training)

        val feedForwardOutput: SimpleMatrix = feedForward.compute(crossAttentionNormalized)
        return feedForwardResidual.addAndNorm(crossAttentionNormalized, feedForwardOutput, training)
    }
}
