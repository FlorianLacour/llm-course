package dev.florian.llm.adapter.transformer

import org.ejml.simple.SimpleMatrix

class TransformerDecoder(private val blocks: List<PostNormDecoderBlock>) {
    fun compute(input: SimpleMatrix, memory: SimpleMatrix, training: Boolean): SimpleMatrix {
      require(blocks.isNotEmpty()) { "Decoder requires at least one block" }

      var result: SimpleMatrix = input
      for (i in blocks.indices) {
          result = blocks[i].compute(result, memory, training)
      }
      return result
    }
}
