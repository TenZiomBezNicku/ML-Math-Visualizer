import type { Matrix } from "./Matrix";
import type { NetworkGradients, NeuralNetwork } from "./Network";

export function SGD(
  network: NeuralNetwork,
  gradients: NetworkGradients,
  learningRate: number = 0.01
): NeuralNetwork {
  if (
    network.weights.length !== gradients.gradWeights.length ||
    network.biases.length !== gradients.gradBiases.length
  ) {
    throw new Error("Gradient dimensions do not match network");
  }

  const updateMatrix = (
    parameters: Matrix,
    gradient: Matrix
  ): Matrix => {
    if (
      parameters.shape[0] !== gradient.shape[0] ||
      parameters.shape[1] !== gradient.shape[1]
    ) {
      throw new Error("Matrix dimensions do not match");
    }

    const data = new Float32Array(parameters.data.length);

    for (let i = 0; i < data.length; i++) {
      data[i] =
        parameters.data[i] -
        learningRate * gradient.data[i];
    }

    return {
      data,
      shape: new Int32Array(parameters.shape)
    };
  };

  return {
    weights: network.weights.map((weights, i) =>
      updateMatrix(weights, gradients.gradWeights[i])
    ),

    biases: network.biases.map((biases, i) =>
      updateMatrix(biases, gradients.gradBiases[i])
    ),

    activations: [...network.activations]
  };
}
