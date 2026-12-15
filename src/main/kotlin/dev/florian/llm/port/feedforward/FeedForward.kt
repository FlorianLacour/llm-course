package dev.florian.llm.port.feedforward

import org.ejml.simple.SimpleMatrix

interface FeedForward {
    fun compute(input: SimpleMatrix): SimpleMatrix
}
