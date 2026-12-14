import { useCallback, useRef, useEffect } from "react";
import type { ParsedCode } from "./App";

interface Point {
  x: number;
  y: number;
}

interface CanvasProps {
  parsedCode: ParsedCode | null;
}

export default function Canvas({ parsedCode }: CanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const camera = useRef({
    x: 0,
    y: 0,
    zoom: 1,
  });

  const dragging = useRef(false);
  const lastMouse = useRef<Point>({ x: 0, y: 0 });

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { x, y, zoom } = camera.current;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.save();

    ctx.translate(canvas.width / 2 + x, canvas.height / 2 + y);

    ctx.scale(zoom, zoom);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1 / zoom;

    for (let i = -2000; i <= 2000; i += 50) {
      ctx.beginPath();
      ctx.moveTo(i, -2000);
      ctx.lineTo(i, 2000);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(-2000, i);
      ctx.lineTo(2000, i);
      ctx.stroke();
    }

    if (parsedCode) {
      const inputSize = Number(parsedCode.model.args[1]);
      const layers = parsedCode.model.layers;
      const neuronLayers = [
        { size: inputSize, label: "Input" },
        ...layers.reduce<{ size: number; label: string }[]>((result, layer) => {
          if (layer.type === "Linear") {
            const size = layer.args.size;
            if (typeof size === "number") {
              result.push({ size, label: `Linear ${size}` });
            }
          } else if (result.length > 0) {
            result[result.length - 1].label += ` + ${layer.type}`;
          }
          return result;
        }, []),
      ];

      if (neuronLayers.every(({ size }) => Number.isInteger(size) && size > 0)) {
        const horizontalGap = 220;
        const verticalGap = 54;
        const radius = 18;
        const firstX = -((neuronLayers.length - 1) * horizontalGap) / 2;
        const nodes = neuronLayers.map(({ size }, layerIndex) =>
          Array.from({ length: size }, (_, neuronIndex) => ({
            x: firstX + layerIndex * horizontalGap,
            y: ((size - 1) * verticalGap) / -2 + neuronIndex * verticalGap,
          })),
        );

        ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
        ctx.lineWidth = 1.5 / zoom;
        for (let layerIndex = 0; layerIndex < nodes.length - 1; layerIndex++) {
          for (const from of nodes[layerIndex]) {
            for (const to of nodes[layerIndex + 1]) {
              ctx.beginPath();
              ctx.moveTo(from.x + radius, from.y);
              ctx.lineTo(to.x - radius, to.y);
              ctx.stroke();
            }
          }
        }

        neuronLayers.forEach(({ label }, layerIndex) => {
          const x = firstX + layerIndex * horizontalGap;
          ctx.fillStyle = "#cbd5e1";
          ctx.font = `${13 / zoom}px sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(
            label,
            x,
            nodes[layerIndex][0].y - radius - 8,
          );

          nodes[layerIndex].forEach((node, neuronIndex) => {
            ctx.beginPath();
            ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
            ctx.fillStyle =
              layerIndex === 0
                ? "#0e7490"
                : layerIndex === nodes.length - 1
                  ? "#15803d"
                  : "#1d4ed8";
            ctx.fill();
            ctx.strokeStyle = "#cbd5e1";
            ctx.lineWidth = 2 / zoom;
            ctx.stroke();

            ctx.fillStyle = "#fff";
            ctx.font = `${12 / zoom}px sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(String(neuronIndex + 1), node.x, node.y);
          });
        });
      }
    }

    ctx.restore();
  }, [parsedCode]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const resize = () => {
      canvas.width = canvas.clientWidth;
      canvas.height = canvas.clientHeight;
      draw();
    };

    resize();

    window.addEventListener("resize", resize);

    return () => {
      window.removeEventListener("resize", resize);
    };
  }, [draw]);

  useEffect(() => {
    draw();
  }, [draw]);

  const onMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    dragging.current = true;

    lastMouse.current = {
      x: e.clientX,
      y: e.clientY,
    };
  };

  const onMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragging.current) return;

    const dx = e.clientX - lastMouse.current.x;
    const dy = e.clientY - lastMouse.current.y;

    camera.current.x += dx;
    camera.current.y += dy;

    lastMouse.current = {
      x: e.clientX,
      y: e.clientY,
    };

    draw();
  };

  const onMouseUp = () => {
    dragging.current = false;
  };

  const onWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();

    const canvas = canvasRef.current;
    if (!canvas) return;

    const rect = canvas.getBoundingClientRect();

    const mouseX = e.clientX - rect.left - canvas.width / 2;
    const mouseY = e.clientY - rect.top - canvas.height / 2;

    const cam = camera.current;
    const oldZoom = cam.zoom;

    const factor = Math.exp(-e.deltaY * 0.001);

    cam.zoom = Math.min(5, Math.max(0.1, oldZoom * factor));

    const newZoom = cam.zoom;

    cam.x = mouseX - (mouseX - cam.x) * (newZoom / oldZoom);
    cam.y = mouseY - (mouseY - cam.y) * (newZoom / oldZoom);

    draw();
  };

  return (
    <canvas
      ref={canvasRef}
      className="w-full h-full cursor-grab active:cursor-grabbing p-4"
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onMouseUp={onMouseUp}
      onMouseLeave={onMouseUp}
      onWheel={onWheel}
      style={{ touchAction: "none" }}
    />
  );
}
