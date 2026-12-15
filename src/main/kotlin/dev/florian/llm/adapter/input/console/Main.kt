package dev.florian.llm.adapter.input.console

import dev.florian.llm.adapter.embedding.EmbeddingTable
import dev.florian.llm.port.embedding.EmbeddingLookup
import org.ejml.simple.SimpleMatrix

object Main {
    @JvmStatic
    fun main(args: Array<String>) {
        val weights: SimpleMatrix = SimpleMatrix(arrayOf(
            doubleArrayOf(1.0, 0.0),
            doubleArrayOf(0.0, 2.0),
            doubleArrayOf(3.0, 1.0)
        ))
        val embeddings: EmbeddingLookup = EmbeddingTable(weights)
        val result: SimpleMatrix = embeddings.lookup(intArrayOf(1, 0, 1))

        println("V1.1 — embedding lookup: chat / le / chat (illustrative weights)")
        println(result)
    }
}
