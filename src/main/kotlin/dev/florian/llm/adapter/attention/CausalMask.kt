package dev.florian.llm.adapter.attention

import org.ejml.simple.SimpleMatrix

class CausalMask {
    fun create(sequenceLength: Int): SimpleMatrix {
        require(sequenceLength > 0) { "Causal mask requires a non-empty sequence" }
        val mask: SimpleMatrix = SimpleMatrix(sequenceLength, sequenceLength)
        for (i: Int in 0 until sequenceLength) {
            for (j: Int in 0 until sequenceLength) {
                mask.set(i, j, if (j <= i) 0.0 else Double.NEGATIVE_INFINITY)
            }
        }
        return mask
    }
}
