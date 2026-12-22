package dev.florian.llm.adapter.position

import dev.florian.llm.port.position.PositionalEncoding
import org.ejml.simple.SimpleMatrix

class PositionalEmbedding(
    private val encoding: PositionalEncoding = SinusoidalPositionalEncoding()
) {
    fun addPositionalEncoding(embeddings: SimpleMatrix): SimpleMatrix {
        val positionalEncoding: SimpleMatrix = encoding.encode(embeddings.numRows, embeddings.numCols)
        return embeddings.plus(positionalEncoding)
    }
}
