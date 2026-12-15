package dev.florian.llm.port.position

import org.ejml.simple.SimpleMatrix

interface PositionalEncoding {
    fun encode(sequenceLength: Int, embeddingDimension: Int): SimpleMatrix
}
