package dev.florian.llm.adapter.transformer

import org.ejml.simple.SimpleMatrix

class TransformerEncoder(private val blocks: List<PostNormEncoderBlock>) {
    fun compute(input: SimpleMatrix, training: Boolean): SimpleMatrix {
        require(blocks.isNotEmpty()) { "Encoder requires at least one block" }

        var result: SimpleMatrix = input
        for (block: PostNormEncoderBlock in blocks) {
            result = block.compute(result, training)
        }
        return result
    }
}
