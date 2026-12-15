@file:Suppress("RedundantExplicitType")

package dev.florian.llm.adapter.embedding

import dev.florian.llm.port.embedding.EmbeddingLookup
import org.ejml.simple.SimpleMatrix

class EmbeddingTable(private val weights: SimpleMatrix) : EmbeddingLookup {
    override fun lookup(tokenIds: IntArray): SimpleMatrix {
        require(tokenIds.all { tokenId: Int -> tokenId >= 0 && tokenId < weights.numRows }) {
            "Token ids must be within the vocabulary: 0 until ${weights.numRows}"
        }
        val embeddingDim: Int = weights.numCols
        val result: SimpleMatrix = SimpleMatrix(tokenIds.size, embeddingDim)
        for (i: Int in tokenIds.indices) {
            val oneHot: SimpleMatrix = SimpleMatrix(1, weights.numRows)
            oneHot.set(0, tokenIds[i], 1.0)
            result.insertIntoThis(i, 0, oneHot.mult(weights))
        }
        return result
    }
}
