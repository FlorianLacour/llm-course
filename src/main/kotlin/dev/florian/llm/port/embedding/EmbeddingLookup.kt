package dev.florian.llm.port.embedding

import org.ejml.simple.SimpleMatrix

interface EmbeddingLookup {
    fun lookup(tokenIds: IntArray): SimpleMatrix
}
