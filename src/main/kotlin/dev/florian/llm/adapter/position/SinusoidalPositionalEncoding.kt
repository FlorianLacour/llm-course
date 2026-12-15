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
        for (pos: Int in 0 until sequenceLength) {
            for (i: Int in 0 until embeddingDimension) {
                val angle: Double = pos / 10000.0.pow((2 * (i / 2)) / embeddingDimension.toDouble())
                encoding[pos, i] = if (i % 2 == 0) sin(angle) else cos(angle)
            }
        }
        return encoding
    }
}
