import { multiplyMatrix, transposeMatrix, type Matrix } from "./Matrix";

export type ActivationName = "Linear" | "ReLU" | "Sigmoid" | "Tanh";

export type NeuralNetwork = {
  weights: Matrix[];
  biases: Matrix[];
  activations: ActivationName[];
};

export const Activations: Record<ActivationName, (x: number) => number> = {
  Linear: (x) => x,
  ReLU: (x) => Math.max(0, x),
  Sigmoid: (x) => 1 / (1 + Math.exp(-x)),
  Tanh: (x) => Math.tanh(x),
};

export const ActivationDerivatives: Record<
  ActivationName,
  (x: number) => number
> = {
  Linear: () => 1,

  ReLU: (x) => (x > 0 ? 1 : 0),

  Sigmoid: (x) => {
    const s = 1 / (1 + Math.exp(-x));
    return s * (1 - s);
  },

  Tanh: (x) => {
    const t = Math.tanh(x);
    return 1 - t * t;
  },
};

export type LayerCache = {
  input: Matrix;
  preActivation: Matrix;
};

export type ForwardResult = {
  output: Matrix;
  cache: LayerCache[];
};

export function forwardLayer(
  input: Matrix,
  weights: Matrix,
  biases: Matrix,
  activation: (x: number) => number = (x) => x,
) {
  const result = multiplyMatrix(input, weights);

  const [rows, cols] = result.shape;

  if (biases.shape[0] !== 1 || biases.shape[1] !== cols) {
    throw new Error("Invalid bias dimensions");
  }

  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const index = i * cols + j;

      result.data[index] += biases.data[j];
    }
  }

  const preActivation: Matrix = {
    data: new Float32Array(result.data),
    shape: new Int32Array(result.shape),
  };

  for (let i = 0; i < result.data.length; i++) {
    result.data[i] = activation(result.data[i]);
  }

  return {
    output: result,
    preActivation,
  };
}

export function forwardPass(
  input: Matrix,
  network: NeuralNetwork,
): ForwardResult {
  const layerCount = network.weights.length;

  // if (
  //   network.biases.length !== layerCount ||
  //   network.activations.length !== layerCount
  // ) {
  //   throw new Error("Invalid network configuration");
  // }

  const cache: LayerCache[] = [];

  let current = input;

  for (let i = 0; i < layerCount; i++) {
    const layerInput = current;

    const result = forwardLayer(
      current,
      network.weights[i],
      network.biases[i],
      Activations[network.activations[i]],
    );

    cache.push({
      input: layerInput,
      preActivation: result.preActivation,
    });

    current = result.output;
  }

  return {
    output: current,
    cache,
  };
}

export type BackwardResult = {
  gradInput: Matrix;
  gradWeights: Matrix;
  gradBiases: Matrix;
};

export function backwardLayer(
  input: Matrix,
  weights: Matrix,
  preActivation: Matrix,
  gradOutput: Matrix,
  activationDerivative: (x: number) => number = () => 1,
): BackwardResult {
  const [batchSize] = input.shape;
  const outputSize = weights.shape[1];

  if (
    gradOutput.shape[0] !== batchSize ||
    gradOutput.shape[1] !== outputSize ||
    preActivation.shape[0] !== batchSize ||
    preActivation.shape[1] !== outputSize
  ) {
    throw new Error("Invalid gradient dimensions");
  }

  const gradZ: Matrix = {
    data: new Float32Array(gradOutput.data.length),
    shape: new Int32Array(gradOutput.shape),
  };

  for (let i = 0; i < gradZ.data.length; i++) {
    gradZ.data[i] =
      gradOutput.data[i] * activationDerivative(preActivation.data[i]);
  }

  const gradWeights = multiplyMatrix(transposeMatrix(input), gradZ);

  const gradBiases: Matrix = {
    data: new Float32Array(outputSize),
    shape: new Int32Array([1, outputSize]),
  };

  for (let i = 0; i < batchSize; i++) {
    for (let j = 0; j < outputSize; j++) {
      gradBiases.data[j] += gradZ.data[i * outputSize + j];
    }
  }

  const gradInput = multiplyMatrix(gradZ, transposeMatrix(weights));

  return {
    gradInput,
    gradWeights,
    gradBiases,
  };
}

export type NetworkGradients = {
  gradInput: Matrix;
  gradWeights: Matrix[];
  gradBiases: Matrix[];
};

export function backwardPass(
  gradOutput: Matrix,
  network: NeuralNetwork,
  cache: LayerCache[],
): NetworkGradients {
  if (cache.length !== network.weights.length) {
    throw new Error("Invalid forward cache");
  }

  const gradWeights: Matrix[] = new Array(cache.length);
  const gradBiases: Matrix[] = new Array(cache.length);

  let currentGradient = gradOutput;

  for (let i = cache.length - 1; i >= 0; i--) {
    const result = backwardLayer(
      cache[i].input,
      network.weights[i],
      cache[i].preActivation,
      currentGradient,
      ActivationDerivatives[network.activations[i]],
    );

    gradWeights[i] = result.gradWeights;
    gradBiases[i] = result.gradBiases;

    currentGradient = result.gradInput;
  }

  return {
    gradInput: currentGradient,
    gradWeights,
    gradBiases,
  };
}
