package dev.florian.llm.adapter.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.attention.SelfAttention
import dev.florian.llm.port.attention.AttentionHeadComputation
import dev.florian.llm.port.projection.QkvProjection
import org.ejml.simple.SimpleMatrix

class AttentionHead(
    private val projection: QkvProjection,
    private val attention: SelfAttention = ScaledDotProductAttention()
) : AttentionHeadComputation {
    override fun compute(queryInput: SimpleMatrix, memory: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix {
        require(queryInput === memory) { "A self-attention head must use the same input for queries, keys and values" }
        return compute(queryInput, mask)
    }

    fun compute(input: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix {
        val qkv: QkvProjectionResult = projection.project(input)
        val attentionResult: AttentionResult = attention.compute(qkv, mask)
        return attentionResult.output
    }

    fun compute(input: SimpleMatrix): SimpleMatrix = compute(input, null)
}
