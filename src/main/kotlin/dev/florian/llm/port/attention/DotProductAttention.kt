package dev.florian.llm.port.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.model.projection.QkvProjectionResult
import org.ejml.simple.SimpleMatrix

interface DotProductAttention {
    fun compute(qkv: QkvProjectionResult, mask: SimpleMatrix?): AttentionResult
}
