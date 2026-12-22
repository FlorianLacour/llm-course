package dev.florian.llm.adapter.position

import dev.florian.llm.port.position.PositionalEncoding
import org.ejml.simple.SimpleMatrix
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin

class SinusoidalPositionalEncoding : PositionalEncoding {
    override fun encode(sequenceLength: Int, embeddingDimension: Int): SimpleMatrix {
        require(sequenceLength >= 0) { "Sequence length must be non-negative" }
        require(embeddingDimension > 0) { "Embedding dimension must be positive" }
        require(embeddingDimension % 2 == 0) { "Embedding dimension must be even" }

        val encoding: SimpleMatrix = SimpleMatrix(sequenceLength, embeddingDimension)
        if (sequenceLength == 0) return encoding

        for (column: Int in 0 until embeddingDimension step 2) {
            val denominator: Double = 10000.0.pow(column / embeddingDimension.toDouble())
            for (pos: Int in 0 until sequenceLength) {
                val angle: Double = pos / denominator
                encoding[pos, column] = sin(angle)
                encoding[pos, column + 1] = cos(angle)
            }
        }
        return encoding
    }
}
