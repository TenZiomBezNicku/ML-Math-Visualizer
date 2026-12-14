export type Matrix = {
  data: Float32Array;
  shape: Int32Array;
};

export function randomMatrix(shape: number[]): Matrix {
  const size = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(size);

  for (let i = 0; i < size; i++) {
    data[i] = Math.random() * 2 - 1;
  }

  return { data, shape: new Int32Array(shape) };
}

export function calculateWeights(
  inputSize: number,
  layers: number[],
): Matrix[] {
  const weights: Matrix[] = [];

  let previousSize = inputSize;

  for (const layerSize of layers) {
    weights.push(randomMatrix([layerSize, previousSize]));
    previousSize = layerSize;
  }

  return weights;
}

export function substractMatrixes(a: Matrix, b: Matrix) {
  const c: Matrix = randomMatrix([...a.shape.values()]);

  for (let i = 0; i < b.data.length; i++) {
    c.data[i] = a.data[i] - b.data[i];
  }

  return c;
}

export function addMatrixes(a: Matrix, b: Matrix) {
  for (let i = 0; i < b.data.length; i++) {
    a.data[i] += b.data[i];
  }

  return a;
}

export function powerMatrix(a: Matrix, b: number) {
  const c = randomMatrix([...a.shape.values()]);

  for (let i = 0; i < a.data.length; i++) {
    c.data[i] = Math.pow(a.data[i], b);
  }

  return c;
}

export function squareMatrix(a: Matrix) {
  return powerMatrix(a, 2);
}

export function meanMatrix(a: Matrix) {
  let mean = 0;

  for (const el of a.data) {
    mean += el;
  }

  return mean / a.data.length;
}

export function multiplyMatrix(a: Matrix, b: Matrix): Matrix {
  const [rowsA, colsA] = a.shape;
  const [rowsB, colsB] = b.shape;

  if (colsA !== rowsB) {
    throw new Error(`Matrix dimensions do not match; ${colsA} ≠ ${rowsB}`);
  }

  const result = new Float32Array(rowsA * colsB);

  for (let i = 0; i < rowsA; i++) {
    for (let j = 0; j < colsB; j++) {
      let sum = 0;

      for (let k = 0; k < colsA; k++) {
        sum += a.data[i * colsA + k] * b.data[k * colsB + j];
      }

      result[i * colsB + j] = sum;
    }
  }

  return {
    data: result,
    shape: new Int32Array([rowsA, colsB]),
  };
}

export const relu = (x: number) => Math.max(0, x);

export function transposeMatrix(matrix: Matrix): Matrix {
  const [rows, cols] = matrix.shape;
  const result = new Float32Array(rows * cols);

  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      result[j * rows + i] = matrix.data[i * cols + j];
    }
  }

  return {
    data: result,
    shape: new Int32Array([cols, rows]),
  };
}

export function toMatrix(data: number[][]): Matrix {
  const rows = data.length;
  const cols = data[0]?.length ?? 0;

  if (!data.every((row) => row.length === cols)) {
    throw new Error("Matrix rows must have the same length");
  }

  return {
    data: new Float32Array(data.flat()),
    shape: new Int32Array([rows, cols]),
  };
}

export function reshape(matrix: Matrix, shape: number[]) {
  matrix.shape = new Int32Array(shape);

  let size = 1;

  for (const s of shape) {
    size *= s;
  }

  if (size == matrix.data.length) {
    return matrix;
  }

  throw new Error(
    `Invalid shape. Input: ${matrix.shape}; Output: ${shape}; debug: ${matrix.data.length}`,
  );
}
