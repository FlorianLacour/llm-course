package dev.florian.llm.adapter.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.model.projection.QkvProjectionResult
import dev.florian.llm.port.attention.SelfAttention
import dev.florian.llm.port.projection.QkvProjection
import org.ejml.simple.SimpleMatrix

class AttentionHead(
    private val projection: QkvProjection,
    private val attention: SelfAttention = ScaledDotProductAttention()
) {
    fun compute(input: SimpleMatrix): SimpleMatrix {
        val qkv: QkvProjectionResult = projection.project(input)
        val attentionResult: AttentionResult = attention.compute(qkv)
        return attentionResult.output
    }
}
