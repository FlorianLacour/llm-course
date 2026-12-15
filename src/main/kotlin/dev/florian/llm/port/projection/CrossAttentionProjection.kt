package dev.florian.llm.port.projection

import dev.florian.llm.model.projection.QkvProjectionResult
import org.ejml.simple.SimpleMatrix

interface CrossAttentionProjection {
    fun project(queryInput: SimpleMatrix, memory: SimpleMatrix): QkvProjectionResult
}
