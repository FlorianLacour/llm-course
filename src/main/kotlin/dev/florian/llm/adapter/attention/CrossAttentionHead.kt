package dev.florian.llm.adapter.attention

import dev.florian.llm.port.attention.DotProductAttention
import dev.florian.llm.port.attention.AttentionHeadComputation
import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.projection.CrossAttentionProjection
import org.ejml.simple.SimpleMatrix

class CrossAttentionHead(
    private val projection: CrossAttentionProjection,
    private val attention: DotProductAttention = ScaledDotProductAttention()
) : AttentionHeadComputation {
    override fun compute(queryInput: SimpleMatrix, memory: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix {
        val qkv: QkvProjectionResult = projection.project(queryInput, memory)
        val attentionResult: AttentionResult = attention.compute(qkv, mask)
        return attentionResult.output
    }

    fun compute(queryInput: SimpleMatrix, memory: SimpleMatrix): SimpleMatrix = compute(queryInput, memory, null)
}
