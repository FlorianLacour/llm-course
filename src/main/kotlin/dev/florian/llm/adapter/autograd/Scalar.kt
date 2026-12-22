package dev.florian.llm.adapter.autograd

/** Graph nodes have reference identity: equal numeric values are not the same variable. */
class Scalar private constructor(
    val value: Double,
    private val parents: List<Scalar>,
    // Receives this node's gradient and adds contributions to its parents' gradients.
    private val backwardRule: (Double) -> Unit
) {
    var gradient: Double = 0.0
        private set

    init {
        require(value.isFinite()) { "Scalar value must be finite" }
    }

    constructor(value: Double) : this(value, emptyList(), { _: Double -> })

    fun add(other: Scalar): Scalar {
        TODO("V1.8: create an addition node and its local backward rule")
    }

    fun multiply(other: Scalar): Scalar {
        TODO("V1.8: create a multiplication node and its local backward rule")
    }

    /** Use the conventional derivative 0 at value = 0, including negative zero. */
    fun relu(): Scalar {
        TODO("V1.8: create a ReLU node and its local backward rule")
    }

    /**
     * Recompute gradients from scratch for this node and all its ancestors.
     * seed is the gradient received by this output; for a scalar loss it defaults to 1.
     * Accumulation occurs across branches within this graph, not across backward calls.
     * Numeric values remain unchanged; this method does not update parameters.
     */
    fun backward(seed: Double = 1.0) {
        require(seed.isFinite()) { "Backward seed must be finite" }
        TODO("V1.8: reset reachable gradients, seed this output and propagate in reverse topological order")
    }

    /** List ancestors before their consumers, visiting each node once by identity. */
    private fun buildTopologicalOrder(): List<Scalar> {
        TODO("V1.8: collect the reachable graph in topological order")
    }
}
