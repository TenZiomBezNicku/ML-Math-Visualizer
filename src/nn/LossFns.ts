import {
  meanMatrix,
  squareMatrix,
  substractMatrixes,
  type Matrix,
} from "./Matrix";

export function MSELoss(target: Matrix, pred: Matrix) {
  return meanMatrix(squareMatrix(substractMatrixes(target, pred)));
}

export function MSEGradient(prediction: Matrix, target: Matrix): Matrix {
  if (prediction.data.length !== target.data.length) {
    throw new Error("Target dimensions do not match");
  }

  const n = prediction.data.length;

  const data = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    data[i] = (2 * (prediction.data[i] - target.data[i])) / n;
  }

  return {
    data,
    shape: new Int32Array(prediction.shape),
  };
}
