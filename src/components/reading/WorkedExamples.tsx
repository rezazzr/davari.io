import { useState } from "react";
import { Choice, type ToolProps } from "./source";

const shots = [[1, 0.95], [2, 0.88], [4, 0.8], [6, 0.6]] as const;

export function CricketShot({ choice, choose }: ToolProps) {
  const [picked, pick] = useState("1");
  const chasing = choice === "chase";
  const shot = shots.find(([runs]) => String(runs) === picked);
  if (!shot) throw new Error("Unknown cricket shot");
  return <>
    <p>Worked example: only one hit remains. Choose an objective and a shot. An unsuccessful shot earns no points.</p>
    <Choice label="Objective" value={choice} onChange={choose} options={[["score", "Set the highest expected score"], ["chase", "Chase one more point"]]} />
    <Choice label="Shot" value={picked} onChange={pick} options={shots.map(([runs]) => [String(runs), `${runs} ${runs === 1 ? "point" : "points"}`])} />
    <p role="status">{chasing
      ? `A successful ${shot[0]}-point shot is enough. Its chance of reaching the target is ${shot[1].toFixed(2)}.`
      : `${shot[0]} × ${shot[1].toFixed(2)} + 0 × ${(1 - shot[1]).toFixed(2)} = ${(shot[0] * shot[1]).toFixed(2)} expected runs.`}</p>
    <ul className="shot-options">{shots.map(([runs, prob]) =>
      <li key={runs}><strong>{runs}-point shot:</strong> {chasing ? `${prob.toFixed(2)} chance` : `${(runs * prob).toFixed(2)} expected runs`}</li>)}</ul>
    <p>{chasing ? "The one-point shot is most likely to succeed." : "The six-point shot has the largest expected immediate score."} This is arithmetic from the environment table, not a match simulation or learned policy.</p>
  </>;
}

export function MemoryShift({ choice, choose }: ToolProps) {
  const [position, setPosition] = useState(0);
  const offsets = choice === "original" ? [1, 0, -1] : [1];
  return <>
    <p>Worked example: one row of a five-position identity matrix. With <code>n_shifts = 3</code>, apply an offset to roll the highlighted entry along the row.</p>
    <Choice label="Shift range" value={choice} onChange={choose} options={[["original", "Original shifts"], ["forward", "Forward shifts"]]} />
    <ol className="memory-row" aria-label="Memory positions">{Array.from({ length: 5 }, (_, i) =>
      <li key={i} data-active={position === i} aria-label={`Position ${i}: ${position === i ? 1 : 0}`}>{position === i ? 1 : 0}</li>)}</ol>
    <div className="reading-buttons">{offsets.map(s =>
      <button key={s} type="button" onClick={() => setPosition(p => (p + s + 5) % 5)}>Shift {s > 0 ? "+" : ""}{s}</button>)}
      <button type="button" onClick={() => setPosition(0)}>Reset row</button>
    </div>
    <p role="status">Active position: {position} (numbered from 0). Permitted offsets: {offsets.join(", ")}.</p>
    <p>This illustrates the saved range expressions, not a replay of trained attention.</p>
  </>;
}

export function KernelWeights({ choice, choose }: ToolProps) {
  const sigma = Number(choice);
  const distances = [1, 2];
  const raw = distances.map(d => Math.exp(-(d * d) / (2 * sigma * sigma)));
  const sum = raw[0] + raw[1];
  return <>
    <p>Worked example: two illustrative neighbors at distances 1 and 2. Each Gaussian weight is divided by the sum of both weights.</p>
    <Choice label="Bandwidth (σ)" value={choice} onChange={choose} options={[["0.5", "0.5"], ["1", "1"], ["2", "2"]]} />
    <div aria-live="polite">{distances.map((d, i) => <label className="weight-row" key={d}>Distance {d}
      <meter min={0} max={1} value={raw[i] / sum} /> <span>{(raw[i] / sum).toFixed(3)}</span>
    </label>)}</div>
    <p>A wider kernel gives the farther neighbor more influence. These weights are not CartPole or Acrobot scores.</p>
  </>;
}
