package dev.florian.llm.port.attention

import dev.florian.llm.model.attention.AttentionResult
import dev.florian.llm.model.projection.QkvProjectionResult

interface SelfAttention {
    fun compute(qkv: QkvProjectionResult): AttentionResult
}
