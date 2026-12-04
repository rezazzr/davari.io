"use client";

import { useState } from "react";
import { skills } from "@/data/skills";
import { useRevealOnScroll } from "@/hooks/useRevealOnScroll";

const CX = 200;
const CY = 180;
const RADIUS = 122;
const LABEL_RADIUS = 142;
const RINGS = [20, 40, 60, 80, 100];

const COUNT = skills.aspects.length;
const ANGLES = skills.aspects.map(
  (_, i) => -Math.PI / 2 + (i * 2 * Math.PI) / COUNT
);

function polarPoint(angle: number, r: number) {
  return {
    x: CX + Math.cos(angle) * r,
    y: CY + Math.sin(angle) * r,
  };
}

function polygonPoints(radii: number[]) {
  return ANGLES.map((angle, i) => {
    const { x, y } = polarPoint(angle, radii[i]);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
}

const DATA_POINTS = ANGLES.map((angle, i) =>
  polarPoint(angle, (skills.percentages[i] / 100) * RADIUS)
);
const DATA_POLYGON = polygonPoints(
  skills.percentages.map((p) => (p / 100) * RADIUS)
);
const RING_POLYGONS = RINGS.map((pct) =>
  polygonPoints(ANGLES.map(() => (pct / 100) * RADIUS))
);
const SPOKE_ENDS = ANGLES.map((angle) => polarPoint(angle, RADIUS));
const LABELS = ANGLES.map((angle, i) => {
  const { x, y } = polarPoint(angle, LABEL_RADIUS);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const textAnchor: "start" | "middle" | "end" =
    Math.abs(cos) < 0.15 ? "middle" : cos > 0 ? "start" : "end";
  const dy = Math.abs(sin) < 0.15 ? "0.35em" : sin > 0 ? "0.7em" : "0em";
  return { label: skills.aspects[i], x, y, textAnchor, dy };
});

const ARIA_LABEL = `Skills radar chart: ${skills.aspects
  .map((s, i) => `${s} ${skills.percentages[i]}%`)
  .join(", ")}`;

export default function SkillsRadarChart() {
  const { ref, isVisible } = useRevealOnScroll({ threshold: 0.3 });
  const [hovered, setHovered] = useState<number | null>(null);

  return (
    <div ref={ref} className="mx-auto max-w-md">
      <h2 className="mb-4 text-xl font-bold">Skills</h2>
      <div className="relative" role="img" aria-label={ARIA_LABEL}>
        <svg
          viewBox="0 0 400 360"
          className="h-auto w-full select-none overflow-visible"
        >
          {/* Concentric grid polygons */}
          {RING_POLYGONS.map((pts, i) => (
            <polygon
              key={RINGS[i]}
              points={pts}
              fill="none"
              className="stroke-black/10 dark:stroke-white/10"
              strokeWidth={1}
            />
          ))}

          {/* Radial axis spokes */}
          {SPOKE_ENDS.map((end, i) => (
            <line
              key={skills.aspects[i]}
              x1={CX}
              y1={CY}
              x2={end.x}
              y2={end.y}
              className="stroke-black/10 dark:stroke-white/10"
              strokeWidth={1}
            />
          ))}

          {/* Animated data polygon & vertices */}
          <g
            style={{
              transformOrigin: `${CX}px ${CY}px`,
              transform: isVisible ? "scale(1)" : "scale(0)",
              transition: "transform 900ms cubic-bezier(0.22, 1, 0.36, 1)",
            }}
          >
            <polygon
              points={DATA_POLYGON}
              fill="rgba(66, 185, 131, 0.15)"
              stroke="#42b983"
              strokeWidth={2}
              strokeLinejoin="round"
            />
            {DATA_POINTS.map((pt, i) => {
              const isActive = hovered === i;
              return (
                <g
                  key={skills.aspects[i]}
                  onMouseEnter={() => setHovered(i)}
                  onMouseLeave={() => setHovered(null)}
                  className="cursor-pointer"
                >
                  <circle cx={pt.x} cy={pt.y} r={12} fill="transparent" />
                  <circle
                    cx={pt.x}
                    cy={pt.y}
                    r={isActive ? 5 : 3.5}
                    fill="#42b983"
                    className="stroke-white dark:stroke-[#1e293b] transition-[r] duration-150"
                    strokeWidth={1.5}
                  />
                </g>
              );
            })}
          </g>

          {/* Axis labels */}
          {LABELS.map((item, i) => (
            <text
              key={item.label}
              x={item.x}
              y={item.y}
              dy={item.dy}
              textAnchor={item.textAnchor}
              onMouseEnter={() => setHovered(i)}
              onMouseLeave={() => setHovered(null)}
              className={`cursor-default text-[11px] transition-colors ${
                hovered === i
                  ? "fill-primary font-semibold"
                  : "fill-black/60 dark:fill-white/70"
              }`}
            >
              {item.label}
            </text>
          ))}
        </svg>

        {hovered !== null && (
          <div
            className="pointer-events-none absolute -translate-x-1/2 -translate-y-full rounded-md bg-slate-900/90 px-2.5 py-1 text-xs font-medium text-white shadow-md dark:bg-slate-800"
            style={{
              left: `${(DATA_POINTS[hovered].x / 400) * 100}%`,
              top: `${Math.max(8, ((DATA_POINTS[hovered].y - 12) / 360) * 100)}%`,
            }}
          >
            {skills.aspects[hovered]}: {skills.percentages[hovered]}%
          </div>
        )}
      </div>
    </div>
  );
}
