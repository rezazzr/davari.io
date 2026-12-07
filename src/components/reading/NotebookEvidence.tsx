import { Fragment, useMemo } from "react";
import { Choice, Original, sourceFigure, Stepper, type ToolProps } from "./source";

function sourceCode(article: HTMLElement, id: string) {
  const code = article.querySelector<HTMLElement>(`#${id} pre code`);
  if (!code) throw new Error(`Missing saved notebook cell: ${id}`);
  return code;
}

function transitionMatrix(article: HTMLElement): number[][] {
  const match = /p=np\.array\((\[\[[\s\S]*?\]\])\)/.exec(sourceCode(article, "transition-matrix").textContent);
  if (!match) throw new Error("Missing FrozenLake transition matrix");
  const matrix: unknown = JSON.parse(match[1]);
  if (!Array.isArray(matrix) || matrix.length !== 16 || !matrix.every(row =>
    Array.isArray(row) && row.length === 16 && row.every(p => typeof p === "number" && p >= 0 && p <= 1) &&
    Math.abs(row.reduce((total, p) => total + p, 0) - 1) < 1e-8)) throw new Error("Invalid FrozenLake transition matrix");
  return matrix;
}

const tile = (n: number) => `(${Math.floor(n / 4)}, ${n % 4})`;

export function StartState({ article, choice, choose }: ToolProps) {
  const matrix = useMemo(() => transitionMatrix(article), [article]);
  const n = Number(choice);
  return <>
    <Choice label="Starting position" value={choice} onChange={choose} options={matrix.map((_, i) => [String(i), tile(i)])} />
    <div className="reading-columns">
      <div><strong>After one move</strong>
        <ul>{matrix[n].map((p, i) => p > 0 && <li key={i}>{tile(i)}: probability {p.toFixed(2)}</li>)}</ul>
        <a href="#transition-matrix">See the saved transition matrix</a>
      </div>
      <Original plate={sourceFigure(article, n + 2)} label="Discounted future occupancy" />
    </div>
    <p>The surface uses the learned SR row divided by its own maximum. Its heights are not one-step probabilities.</p>
  </>;
}

function episode(article: HTMLElement) {
  const cells = article.querySelectorAll(".report-storyboard > div");
  if (cells.length !== 8) throw new Error("Expected eight recorded storyboard steps");
  let total = 0;
  return Array.from(cells, (cell, i) => {
    const transcript = cell.querySelector("pre code")?.textContent;
    if (!transcript) throw new Error(`Missing transcript for step ${i + 1}`);
    const reward = /reward received[^:\n]*:\s*(-?\d+(?:\.\d+)?)/i.exec(transcript);
    if (reward) total += Number(reward[1]);
    else if (i !== 7 || !transcript.includes("True")) throw new Error(`Missing reward for step ${i + 1}`);
    return { plate: sourceFigure(article, i + 6), transcript, total };
  });
}

export function RoadEpisode({ article, choice, choose }: ToolProps) {
  const steps = useMemo(() => episode(article), [article]);
  const n = Number(choice), step = steps[n - 1];
  return <>
    <Stepper label="Recorded step" step={n} count={steps.length} onChange={choose} />
    <div className="reading-columns">
      <Original plate={step.plate} label={`Recorded observation ${n}`} />
      <div><strong>Following transcript</strong><pre><code>{step.transcript}</code></pre>
        <p role="status">Running reward: {step.total}. {n === 8 && "Terminal status only; no further action or reward."}</p>
      </div>
    </div>
    <p>These are the eight saved outputs, not live guidance. Steps 3 and 4 repeat an image. The plotting call uses the prior observation.</p>
  </>;
}

const updates = [
  { anchor: "policy-both", label: "Actor and critic traces", trace: [5, 6], critic: [26, 31], actor: [27, 28, 29, 30, 32] },
  { anchor: "policy-critic", label: "Critic trace only", trace: [5], critic: [25, 26], actor: [27, 28, 29, 30] },
  { anchor: "policy-one-step", label: "No traces", trace: [], critic: [24], actor: [25, 26, 27, 28, 29] },
] as const;

function highlightedLines(code: HTMLElement) {
  const lines: { value: string; className: string }[][] = [[]];
  const walker = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const classes: string[] = [];
    for (let el = node.parentElement; el && el !== code; el = el.parentElement) classes.push(el.className);
    for (const [i, value] of (node.nodeValue ?? "").split("\n").entries()) {
      if (i) lines.push([]);
      if (value) lines[lines.length - 1].push({ value, className: classes.join(" ") });
    }
  }
  return lines;
}

export function PolicyUpdates({ article, choice, choose }: ToolProps) {
  const sources = useMemo(() => updates.map(m => highlightedLines(sourceCode(article, m.anchor))), [article]);
  if (choice !== "trace" && choice !== "critic" && choice !== "actor") throw new Error("Unknown update phase");
  return <>
    <Choice label="Show original lines for" value={choice} onChange={choose}
      options={[["trace", "Trace initialization"], ["critic", "Critic update"], ["actor", "Actor update"]]} />
    <div className="reading-columns">{updates.map((method, index) => {
      const source = sources[index];
      const lines = method[choice].map(line => {
        if (source[line - 1] === undefined) throw new Error(`Missing line ${line} in ${method.anchor}`);
        return source[line - 1];
      });
      return <div key={method.anchor}><strong>{method.label}</strong>
        {lines.length ? <pre><code>{lines.map((tokens, i) => <Fragment key={method[choice][i]}>
          {i > 0 && "\n"}{tokens.map((token, j) => <span key={j} className={token.className}>{token.value}</span>)}
        </Fragment>)}</code></pre> : <p>Not maintained.</p>}
        <a href={`#${method.anchor}`}>Read the complete function</a>
      </div>;
    })}</div>
    <p>Only lines from the selected phase are shown. Each link keeps the complete original listing available.</p>
  </>;
}
