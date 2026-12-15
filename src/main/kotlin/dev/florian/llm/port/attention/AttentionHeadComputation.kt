package dev.florian.llm.port.attention

import org.ejml.simple.SimpleMatrix

interface AttentionHeadComputation {
    fun compute(queryInput: SimpleMatrix, memory: SimpleMatrix, mask: SimpleMatrix?): SimpleMatrix
}
