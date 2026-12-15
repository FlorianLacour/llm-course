package dev.florian.llm.domain.port

import org.ejml.simple.SimpleMatrix

interface EmbeddingLookup {
    fun lookup(tokenIds: IntArray): SimpleMatrix
}
