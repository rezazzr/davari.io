import Image from "next/image";
import { useId } from "react";

export interface ToolProps {
  article: HTMLElement;
  choice: string;
  choose: (value: string) => void;
}

export function sourceFigure(article: HTMLElement, number: number) {
  const figure = article.querySelector<HTMLElement>(`#figure-${number}`);
  const link = figure?.querySelector<HTMLAnchorElement>(":scope > a");
  const img = link?.querySelector("img");
  const width = Number(img?.getAttribute("width"));
  const height = Number(img?.getAttribute("height"));
  if (!link || !img || !width || !height || !link.pathname.startsWith("/assets/img/")) {
    throw new Error(`Missing native image or dimensions for figure ${number}`);
  }
  return { number, src: link.pathname, width, height, alt: img.alt };
}

type Plate = ReturnType<typeof sourceFigure>;
export type Rectangle = readonly [x: number, y: number, width: number, height: number];

export function Original({ plate, label, backed }: { plate: Plate; label: string; backed?: boolean }) {
  return (
    <div className="reading-plate">
      <strong>{label}</strong>
      <Image unoptimized src={plate.src} width={plate.width} height={plate.height} alt={plate.alt}
        className={backed ? "diagram-plate" : undefined} />
      <a href={`#figure-${plate.number}`}>Figure {plate.number} in the article</a>
    </div>
  );
}

export function Crop({ plate, rect, label }: { plate: Plate; rect: Rectangle; label: string }) {
  return (
    <div className="reading-plate">
      <strong>{label}</strong>
      <svg viewBox={rect.join(" ")} role="img" aria-label={`${label}. Detail of figure ${plate.number}.`}>
        <image href={plate.src} width={plate.width} height={plate.height} />
      </svg>
    </div>
  );
}

export function Choice({ label, value, options, onChange }: {
  label: string; value: string; options: ReadonlyArray<readonly [string, string]>; onChange: (value: string) => void;
}) {
  const id = useId();
  return <div className="reading-choice"><label htmlFor={id}>{label}</label>
    <select id={id} value={value} onChange={event => onChange(event.target.value)}>
      {options.map(([key, text]) => <option value={key} key={key}>{text}</option>)}
    </select>
  </div>;
}

export function Stepper({ label, step, count, onChange }: {
  label: string; step: number; count: number; onChange: (value: string) => void;
}) {
  return <div className="reading-steps">
    <button type="button" disabled={step === 1} onClick={() => onChange(String(step - 1))}>Previous</button>
    <label>{label} {step} of {count}
      <input type="range" min={1} max={count} step={1} value={step}
        aria-valuetext={`${label} ${step} of ${count}`} onChange={e => onChange(e.target.value)} />
    </label>
    <button type="button" disabled={step === count} onClick={() => onChange(String(step + 1))}>Next</button>
  </div>;
}
