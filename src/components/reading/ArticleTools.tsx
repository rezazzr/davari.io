"use client";

import { lazy, Suspense, useEffect, useRef, useState, type ComponentType, type RefObject } from "react";
import { createPortal } from "react-dom";
import type { ToolProps } from "./source";

interface Tool {
  label: string;
  initial: string;
  initiallyOpen?: boolean;
  Panel: ComponentType<ToolProps>;
}

const tools: Readonly<Record<string, Tool | undefined>> = {
  "policy-plots": { label: "Compare three methods at one discount factor", initial: "6", Panel: lazy(() => import("./VisualComparisons").then(m => ({ default: m.PolicyPlots }))) },
  "vae-frames": { label: "Follow one saved interpolation frame", initial: "5", Panel: lazy(() => import("./VisualComparisons").then(m => ({ default: m.VaeFrames }))) },
  "attention-clues": { label: "Where did you look first?", initial: "masked", initiallyOpen: true, Panel: lazy(() => import("./VisualComparisons").then(m => ({ default: m.AttentionClues }))) },
  "cricket-shot": { label: "Explore the last hit", initial: "score", Panel: lazy(() => import("./WorkedExamples").then(m => ({ default: m.CricketShot }))) },
  "sr-state": { label: "Compare one move with future occupancy", initial: "0", Panel: lazy(() => import("./NotebookEvidence").then(m => ({ default: m.StartState }))) },
  "memory-shift": { label: "Try a shift on five memory positions", initial: "original", Panel: lazy(() => import("./WorkedExamples").then(m => ({ default: m.MemoryShift }))) },
  "kernel-weights": { label: "Inspect two neighbors at different bandwidths", initial: "1", Panel: lazy(() => import("./WorkedExamples").then(m => ({ default: m.KernelWeights }))) },
  "road-episode": { label: "Follow the recorded episode one step at a time", initial: "1", Panel: lazy(() => import("./NotebookEvidence").then(m => ({ default: m.RoadEpisode }))) },
  "vae-textures": { label: "Inspect the same region in all three faces", initial: "whole", Panel: lazy(() => import("./VisualComparisons").then(m => ({ default: m.VaeTextures }))) },
  "adam-panels": { label: "Inspect a panel from figure 2", initial: "whole", Panel: lazy(() => import("./VisualComparisons").then(m => ({ default: m.AdamPanels }))) },
  "policy-updates": { label: "Compare just the update lines", initial: "trace", Panel: lazy(() => import("./NotebookEvidence").then(m => ({ default: m.PolicyUpdates }))) },
  "attention-architecture": { label: "Compare the two translation architectures", initial: "3", Panel: lazy(() => import("./VisualComparisons").then(m => ({ default: m.AttentionArchitecture }))) },
};

interface Mount {
  host: HTMLElement;
  article: HTMLElement;
  name: string;
  tool: Tool;
}

function Disclosure({ name, tool, article, host }: Mount) {
  const details = useRef<HTMLDetailsElement>(null);
  const [open, setOpen] = useState(Boolean(tool.initiallyOpen));
  const [choice, choose] = useState(tool.initial);

  useEffect(() => {
    function openLinkedTool() {
      if (location.hash.slice(1) === host.id) setOpen(true);
    }
    openLinkedTool();
    window.addEventListener("hashchange", openLinkedTool);
    function selectFromArticle(event: MouseEvent) {
      if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      if (!(event.target instanceof Element) || !details.current) return;
      const link = event.target.closest<HTMLAnchorElement>(`a[data-tool-target="${name}"]`);
      if (!link || link.dataset.choice === undefined) return;
      event.preventDefault();
      choose(link.dataset.choice);
      setOpen(true);
      details.current.open = true;
      details.current.querySelector("summary")?.focus();
    }
    article.addEventListener("click", selectFromArticle);
    return () => {
      article.removeEventListener("click", selectFromArticle);
      window.removeEventListener("hashchange", openLinkedTool);
    };
  }, [name, article, host]);

  return <details className="reading-tool" ref={details} open={open} onToggle={e => setOpen(e.currentTarget.open)}>
    <summary>{tool.label}</summary>
    {open && <div className="reading-tool-body"><Suspense fallback={<p role="status">Loading the reading tool…</p>}>
      <tool.Panel article={article} choice={choice} choose={choose} />
    </Suspense></div>}
  </details>;
}

export default function ArticleTools({ reader }: { reader: RefObject<HTMLDivElement | null> }) {
  const [mounts, setMounts] = useState<Mount[]>([]);
  useEffect(() => {
    const article = reader.current?.querySelector("article");
    if (!article) return;
    setMounts(Array.from(article.querySelectorAll<HTMLElement>("[data-reading-tool]"), host => {
      const name = host.dataset.readingTool ?? "";
      const tool = tools[name];
      if (!tool) throw new Error(`Unknown article reading tool: ${name}`);
      return { host, article, name, tool };
    }));
  }, [reader]);
  return mounts.map(mount => createPortal(<Disclosure {...mount} />, mount.host, mount.name));
}
