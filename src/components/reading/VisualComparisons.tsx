import { Choice, Crop, Original, sourceFigure, Stepper, type Rectangle, type ToolProps } from "./source";

const methods = ["Actor and critic traces", "Critic trace only", "No traces"];

export function PolicyPlots({ article, choice, choose }: ToolProps) {
  return <>
    <Choice label="Discount factor (γ)" value={choice} onChange={choose}
      options={Array.from({ length: 9 }, (_, i) => [String(i + 1), `0.${i + 1}`])} />
    <div className="reading-columns">{methods.map((label, i) =>
      <Original key={label} label={label} plate={sourceFigure(article, Number(choice) + 10 * i)} />)}</div>
    <p>Each original plot retains its own y-axis. The series are accumulated, not newly averaged; the one-step update does not use λ. <a href="#232-plots">Read the plotting note.</a></p>
  </>;
}

// Pixel boundaries of the eleven saved columns in the native 2834 × 850 strip.
const seams = [37, 291, 544, 798, 1052, 1305, 1559, 1812, 2066, 2320, 2573, 2827];
export function VaeFrames({ article, choice, choose }: ToolProps) {
  const plate = sourceFigure(article, 6);
  const n = Number(choice), x = seams[n - 1], width = seams[n] - x;
  return <>
    <Stepper label="Saved frame" step={n} count={11} onChange={choose} />
    <div className="reading-columns frame-pair">
      <Crop plate={plate} rect={[x, 128, width, 280]} label="(a) Latent space" />
      <Crop plate={plate} rect={[x - 12, 557, width, 280]} label="(b) Pixel blend" />
    </div>
    <p>Both crops come from the same column of <a href="#figure-6">the original strip</a>. The red circles are the report’s annotations.</p>
  </>;
}

const regions: Record<string, Rectangle> = { whole: [0, 0, 299, 299], forehead: [88, 85, 110, 75], nose: [113, 156, 110, 75] };
export function VaeTextures({ article, choice, choose }: ToolProps) {
  const plate = sourceFigure(article, 2);
  const [x, y, w, h] = regions[choice];
  return <>
    <Choice label="Region" value={choice} onChange={choose} options={[["whole", "Whole face"], ["forehead", "Forehead"], ["nose", "Nose"]]} />
    <div className="reading-columns">{["Transposed convolution", "Nearest neighbor", "Bilinear"].map((label, i) =>
      <Crop key={label} plate={plate} rect={[[5, 425, 828][i] + x, 74 + y, w, h]} label={label} />)}</div>
    <p>Equal magnification of corresponding regions, not pixel-aligned faces. No sharpening or smoothing is applied.</p>
  </>;
}

export function AttentionClues({ article, choice, choose }: ToolProps) {
  const revealed = choice === "annotated";
  return <>
    <p>Look at the covered end of the stick. Which details helped you guess what was beneath it?</p>
    <div className="clue-panel"><Crop plate={sourceFigure(article, 1)} rect={[revealed ? 452 : 0, 0, 348, 350]}
      label={revealed ? "(b) The annotated photograph" : "(a) The masked photograph"} /></div>
    <button type="button" aria-expanded={revealed} aria-controls="attention-answer" onClick={() => choose(revealed ? "masked" : "annotated")}>
      {revealed ? "Return to the masked panel" : "Show the author's clues"}
    </button>
    <p id="attention-answer" hidden={!revealed}>The fingers, stick and syrup are clues. The pink and gray marks illustrate human attention, not measured model weights.</p>
  </>;
}

const experiments = [
  ["a", "Synthetic", "The rare informative gradient determines the expected slope."],
  ["b", "Logistic regression", "MNIST loss in the convex setting."],
  ["c", "Neural network", "MNIST loss in the nonconvex setting."],
  ["d", "VAE", "The report's extension, not a fourth reproduction. The losses may approach the same value."],
] as const;
export function AdamPanels({ article, choice, choose }: ToolProps) {
  const plate = sourceFigure(article, 2);
  const i = experiments.findIndex(([id]) => id === choice);
  const w = plate.width / 2, h = plate.height / 2;
  return <>
    <Choice label="Experiment" value={choice} onChange={choose} options={[["whole", "Whole figure"], ...experiments.map(([id, name]) => [id, name] as const)]} />
    <div className="single-plate">{choice === "whole" ? <Original plate={plate} label="All four panels" /> : <>
      <Crop plate={plate} rect={[(i % 2) * w, Math.floor(i / 2) * h, w, h]} label={`(${choice}) ${experiments[i][1]}`} />
      <p>{experiments[i][2]}</p>
    </>}</div>
  </>;
}

export function AttentionArchitecture({ article, choice, choose }: ToolProps) {
  const fixed = choice === "3";
  return <>
    <Choice label="Context" value={choice} onChange={choose} options={[["3", "Single context"], ["4", "Attention"]]} />
    <div className="single-plate"><Original plate={sourceFigure(article, Number(choice))} backed
      label={fixed ? "A fixed context vector" : "A context for each output"} /></div>
    <p>{fixed ? "The encoder passes one summary to the decoder." : "The additional paths connect each decoder context to the source states; brighter red paths indicate greater attention."} Both diagrams translate “Watermelon is delicious.”</p>
  </>;
}
