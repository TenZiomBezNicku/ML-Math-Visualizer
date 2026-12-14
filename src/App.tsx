import { useRef, useState } from "react";
import "./App.css";
import * as Matrix from "./nn/Matrix";
import { backwardPass, forwardPass, type NeuralNetwork } from "./nn/Network";
import Canvas from "./Canvas";
import { MSEGradient, MSELoss } from "./nn/LossFns";
import { SGD } from "./nn/Optims";

type Layer = {
  type: string;
  args: Record<string, string | number>;
};

type TrainingInstruction = {
  type: string;
  args: any[];
};

type Dataset = {
  input: Matrix.Matrix;
  target: Matrix.Matrix;
};

export type ParsedCode = {
  model: {
    args: string[];
    layers: Layer[];
  };
  training: TrainingInstruction[];
  dataset: { args: string[]; data?: Dataset };
};

const layerRules = [
  {
    regex: /^Linear (\d+);$/,
    parse: (m: RegExpMatchArray): Layer => ({
      type: "Linear",
      args: { size: Number(m[1]) },
    }),
  },
  {
    regex: /^ReLU;$/,
    parse: (): Layer => ({
      type: "ReLU",
      args: {},
    }),
  },
  {
    regex: /^Sigmoid;$/,
    parse: (): Layer => ({
      type: "Sigmoid",
      args: {},
    }),
  },
  {
    regex: /^Tanh;$/,
    parse: (): Layer => ({
      type: "Tanh",
      args: {},
    }),
  },
];

const trainingRules = [
  {
    regex: /^zerograd;$/,
    parse: (): TrainingInstruction => ({
      type: "zerograd",
      args: [],
    }),
  },
  {
    regex: /^model\s+(.+);$/,
    parse: (m: RegExpMatchArray): TrainingInstruction => ({
      type: "model",
      args: m[1].trim().split(/\s+/),
    }),
  },
  {
    regex: /^loss;$/,
    parse: (): TrainingInstruction => ({
      type: "loss",
      args: [],
    }),
  },
  {
    regex: /^backward;$/,
    parse: (): TrainingInstruction => ({
      type: "backward",
      args: [],
    }),
  },
  {
    regex: /^optimstep;$/,
    parse: (): TrainingInstruction => ({
      type: "optimstep",
      args: [],
    }),
  },
];

function parseMatrix(value: string): number[][] {
  return value
    .trim()
    .replace(/^\[|\]$/g, "")
    .split(/\],\s*\[/)
    .map((row) => {
      const values = row.replace(/^\[|\]$/g, "");

      return values.split(",").map((v) => {
        const n = Number(v.trim());

        if (!Number.isFinite(n)) {
          throw new Error(`Invalid matrix value: ${v}`);
        }

        return n;
      });
    });
}

function parse(code: string): ParsedCode {
  const result: ParsedCode = {
    model: {
      args: [],
      layers: [],
    },
    training: [],
    dataset: { args: [] },
  };

  let section: "model" | "dataset" | "training" | null = null;

  const lines = code.split(/\r?\n/);

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const line = rawLine.trim();

    if (!line) continue;

    const modelMatch = line.match(/^model\s+(.+):$/);

    if (modelMatch) {
      section = "model";
      result.model.args = modelMatch[1].trim().split(/\s+/);
      continue;
    }

    const datasetMatch = line.match(/^dataset\s+(.+):$/);

    if (datasetMatch) {
      section = "dataset";
      result.dataset.args = datasetMatch[1].trim().split(/\s+/);
      continue;
    }

    if (line === "training:") {
      section = "training";
      continue;
    }

    if (!section) {
      throw new Error(`Instruction outside section: ${line}`);
    }

    if (section === "model") {
      const rule = layerRules.find((r) => r.regex.test(line));

      if (!rule) {
        throw new Error(`Unknown model instruction: ${line}`);
      }

      result.model.layers.push(rule.parse(line.match(rule.regex)!));

      continue;
    }

    if (section === "dataset") {
      const datasetMatch = line.match(/^input\s+\[$/);

      if (datasetMatch) {
        const inputLines: string[] = [];
        let inputClosed = false;

        while (++i < lines.length) {
          const matrixLine = lines[i].trim();

          if (matrixLine === "]") {
            inputClosed = true;
            break;
          }

          inputLines.push(matrixLine);
        }

        if (!inputClosed) {
          throw new Error("Unclosed dataset input matrix");
        }

        i++;

        const targetMatch = lines[i]?.trim().match(/^target\s+\[$/);

        if (!targetMatch) {
          throw new Error("Expected target matrix after input");
        }

        const targetLines: string[] = [];
        let targetClosed = false;

        while (++i < lines.length) {
          const matrixLine = lines[i].trim();

          if (matrixLine === "];") {
            targetClosed = true;
            break;
          }

          targetLines.push(matrixLine);
        }

        if (!targetClosed) {
          throw new Error("Unclosed dataset target matrix");
        }

        const input = parseMatrix("[" + inputLines.join(" ") + "]");

        const target = parseMatrix("[" + targetLines.join(" ") + "]");

        if (input.length !== target.length) {
          throw new Error(
            "Dataset input and target must have the same number of rows",
          );
        }

        const inputMat = Matrix.toMatrix(input);
        const targetMat = Matrix.toMatrix(target);

        result.dataset.data = {
          input: inputMat,
          target: targetMat,
        };

        continue;
      }

      throw new Error(`Unknown dataset instruction: ${line}`);
    }

    if (section === "training") {
      const matrixMatch = line.match(/^(model)\s+\[$/);

      if (matrixMatch) {
        const type = matrixMatch[1];
        const matrixLines: string[] = [];
        let closed = false;

        while (++i < lines.length) {
          const matrixLine = lines[i].trim();

          if (matrixLine === "];") {
            closed = true;
            break;
          }

          matrixLines.push(matrixLine);
        }

        if (!closed) {
          throw new Error(`Unclosed ${type} matrix`);
        }

        const matrix = parseMatrix("[" + matrixLines.join(" ") + "]");

        result.training.push({
          type,
          args: [matrix],
        });

        continue;
      }

      const rule = trainingRules.find((r) => r.regex.test(line));

      if (!rule) {
        throw new Error(`Unknown training instruction: ${line}`);
      }

      result.training.push(rule.parse(line.match(rule.regex)!));
    }
  }

  return result;
}

function App() {
  const [code, setCode] = useState(
    `model MyModel 1:
 Linear 1;

dataset MyModel:
 input [
  [-2],
  [-1],
  [0],
  [1],
  [2]
 ]
 target [
  [5],
  [3],
  [1],
  [-1],
  [-3]
 ];`,

    // training:
    //  zerograd;

    //  loss;

    //  backward;
    //  optimstep;`,
  );

  const [parsedCode, setParsedCode] = useState<ParsedCode | null>(null);
  const network = useRef<NeuralNetwork>({
    biases: [],
    weights: [],
    activations: [],
  });

  const data = useRef<Dataset>({
    input: { data: new Float32Array(), shape: new Int32Array() },
    target: { data: new Float32Array(), shape: new Int32Array() },
  });

  const [steps, setSteps] = useState(0);
  const [loss, setLoss] = useState<number | null>(null);

  const build = () => {
    network.current = {
      biases: [],
      weights: [],
      activations: [],
    };

    const parsed = parse(code);

    const modelInputSize = Number(parsed.model.args[1]);
    let modelOutputSize = 0;

    for (let i = parsed.model.layers.length - 1; i >= 0; i--) {
      const outputSize = parsed.model.layers[i].args["size"];
      if (outputSize && typeof outputSize == "number") {
        modelOutputSize = outputSize;
        break;
      }
    }

    for (const trainstep of parsed.training) {
      switch (trainstep.type) {
        case "model":
          for (const row of trainstep.args[0]) {
            if (row.length != modelInputSize)
              return alert("Invalid forward pass input.");
          }
          break;
        case "loss":
          if (trainstep.args.length != 0)
            return alert("The loss function takes no arguments");
          // for (const row of trainstep.args[0]) {
          //   if (row.length != modelOutputSize)
          //     return alert("Invalid loss function input.");
          // }
          break;
      }
    }

    if (!parsed.dataset.data) return alert("Dataset not found.");

    if (
      parsed.dataset.data.input.shape[1] != modelInputSize ||
      parsed.dataset.data.target.shape[1] != modelOutputSize
    )
      return alert("Invalid dataset.");

    data.current = parsed.dataset.data;

    network.current.weights = [];
    network.current.biases = [];

    let previousSize = modelInputSize;

    for (const layer of parsed.model.layers) {
      network.current.activations.push(
        layer.type as "Linear" | "ReLU" | "Sigmoid" | "Tanh",
      );

      if (layer.type !== "Linear") continue;

      const outputSize = layer.args["size"];

      if (typeof outputSize !== "number") continue;

      network.current.weights.push(
        Matrix.randomMatrix([previousSize, outputSize]),
      );

      network.current.biases.push(Matrix.randomMatrix([1, outputSize]));

      previousSize = outputSize;
    }

    setParsedCode(parsed);

    setSteps(0);

    console.log(forwardPass(data.current.input, network.current));
  };

  const step = () => {
    const forward = forwardPass(data.current.input, network.current);

    const prediction = forward.output;

    const gradOutput = MSEGradient(prediction, data.current.target);

    const gradients = backwardPass(gradOutput, network.current, forward.cache);

    network.current = SGD(network.current, gradients, 0.01);

    console.log(forwardPass(data.current.input, network.current));

    setLoss(MSELoss(data.current.target, prediction));

    setSteps((v) => v + 1);
  };

  return (
    <div className="h-screen p-4">
      <nav className="h-1/18 flex items-center justify-between px-4">
        <h1 className="text-2xl">ML Math Visualizer</h1>
        <button
          className="bg-blue-500 p-4 rounded-xl hover:bg-blue-600"
          onClick={build}
        >
          Build
        </button>
      </nav>
      <div className="p-2 h-17/18 min-h-0 grid grid-rows-[67%_33%]">
        <div className="grid grid-cols-[25%_45%_30%]">
          <div className="window flex flex-col min-h-0" id="editor">
            <h3 className="ml-4 mt-2 shrink-0">Model Code Editor</h3>
            <div className="flex-1 min-h-0 mx-4 my-2">
              <textarea
                className="w-full h-full min-h-0 box-border resize-none"
                value={code}
                onChange={(e) => setCode(e.target.value)}
              />
            </div>
          </div>
          <div className="window flex flex-col min-h-0" id="arch">
            <h3 className="ml-4 mt-2">Model Architecture</h3>
            <Canvas parsedCode={parsedCode} />
          </div>
          <div className="window" id="output-viewer">
            <h3 className="ml-4 mt-2">Output Viewer</h3>
          </div>
        </div>
        <div className="grid grid-cols-[25%_40%_35%]">
          <div className="window" id="controls">
            <h3 className="ml-4 mt-2">Training Controls</h3>
            <div id="train-controls" className="flex">
              <button
                className="bg-blue-500 p-4 mx-auto mt-2 rounded-xl hover:bg-blue-600"
                onClick={step}
              >
                Train Step
              </button>
              {/* <button className="bg-purple-700 p-4 mx-auto mt-2 rounded-xl hover:bg-purple-800">
                Train Loop
              </button> */}
              {/* <button className="bg-green-600 p-4 mx-auto mt-2 rounded-xl hover:bg-green-700">
                Operation Step
              </button> */}
            </div>
            <p className="ml-4 mt-2">Steps: {steps}</p>
          </div>
          <div className="window" id="loss">
            <h3 className="ml-4 mt-2">Loss over Time</h3>
            <p className="ml-4 mt-2">Loss: {loss ?? "Uncalculated"}</p>
          </div>
          <div className="window flex flex-col min-h-0" id="tensor-inspector">
            <h3 className="ml-4 mt-2">Tensor Inspector</h3>
            <div className="overflow-y-auto px-4 py-2"></div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
