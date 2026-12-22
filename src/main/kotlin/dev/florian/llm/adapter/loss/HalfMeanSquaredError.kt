package dev.florian.llm.adapter.loss

import org.ejml.simple.SimpleMatrix

class HalfMeanSquaredError {
    fun compute(predictions: SimpleMatrix, targets: SimpleMatrix): Double {
        validateInputs(predictions, targets)
        var sum: Double = 0.0
        for (row: Int in 0 until predictions.numRows) {
            for (column: Int in 0 until predictions.numCols) {
                val diff: Double = predictions[row, column] - targets[row, column]
                sum += diff * diff
            }
        }
        return 0.5 * sum / (predictions.numRows * predictions.numCols)
    }

    fun backward(predictions: SimpleMatrix, targets: SimpleMatrix): SimpleMatrix {
        validateInputs(predictions, targets)
        val gradient: SimpleMatrix = SimpleMatrix(predictions.numRows, predictions.numCols)
        for (row: Int in 0 until predictions.numRows) {
            for (column: Int in 0 until predictions.numCols) {
                gradient[row, column] = (predictions[row, column] - targets[row, column]) / (predictions.numRows * predictions.numCols)
            }
        }
        return gradient
    }

    private fun validateInputs(predictions: SimpleMatrix, targets: SimpleMatrix) {
        require(predictions.numRows == targets.numRows && predictions.numCols == targets.numCols) {
            "Predictions and targets must have the same shape"
        }
        require(predictions.numRows > 0 && predictions.numCols > 0) {
            "Predictions and targets must not be empty"
        }
        for (row: Int in 0 until predictions.numRows) {
            for (column: Int in 0 until predictions.numCols) {
                require(predictions[row, column].isFinite() && targets[row, column].isFinite()) {
                    "Predictions and targets must be finite"
                }
            }
        }
    }
}
