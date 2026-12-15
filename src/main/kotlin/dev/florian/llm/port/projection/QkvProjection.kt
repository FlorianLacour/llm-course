package dev.florian.llm.port.projection

import dev.florian.llm.model.projection.QkvProjectionResult
import org.ejml.simple.SimpleMatrix

interface QkvProjection {
    fun project(input: SimpleMatrix): QkvProjectionResult
}
