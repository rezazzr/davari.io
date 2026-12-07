"use client";

import Image from "next/image";
import { useEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";

interface SelectedFigure {
  src: string;
  label: string;
  alt: string;
  width: number;
  height: number;
}

export default function ReportReader({ children }: { children: ReactNode }) {
  const reader = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLAnchorElement>(null);
  const [figure, setFigure] = useState<SelectedFigure | null>(null);

  useEffect(() => {
    const contents = reader.current?.querySelector<HTMLDetailsElement>(".report-contents");
    const desktop = matchMedia("(min-width: 48rem)");
    function sizeContents() {
      if (contents) contents.open = desktop.matches;
    }
    sizeContents();
    desktop.addEventListener("change", sizeContents);

    let closedForScreen: HTMLDetailsElement[] = [];
    function expandForPrint() {
      closedForScreen = Array.from(reader.current?.querySelectorAll<HTMLDetailsElement>(".prose details:not([open])") ?? []);
      closedForScreen.forEach(item => { item.open = true; });
    }
    function restoreAfterPrint() {
      closedForScreen.forEach(item => { item.open = false; });
      closedForScreen = [];
    }
    window.addEventListener("beforeprint", expandForPrint);
    window.addEventListener("afterprint", restoreAfterPrint);
    return () => {
      desktop.removeEventListener("change", sizeContents);
      window.removeEventListener("beforeprint", expandForPrint);
      window.removeEventListener("afterprint", restoreAfterPrint);
    };
  }, []);

  useEffect(() => {
    if (figure) dialog.current?.showModal();
  }, [figure]);

  function openFigure(event: MouseEvent<HTMLDivElement>) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (!(event.target instanceof Element) || typeof dialog.current?.showModal !== "function") return;
    const link = event.target.closest<HTMLAnchorElement>("figure > a");
    const img = link?.querySelector("img");
    if (!link || !img) return;
    event.preventDefault();
    trigger.current = link;
    setFigure({
      src: link.pathname,
      label: link.parentElement?.id.replace(/^figure-(\d+)$/, "Figure $1") || "Enlarged figure",
      alt: img.alt, width: Number(img.getAttribute("width")), height: Number(img.getAttribute("height")),
    });
  }

  return (
    <div className="project-report" ref={reader} onClick={openFigure}>
      {children}
      <dialog ref={dialog} className="figure-viewer" aria-labelledby="viewer-label"
        onClick={event => { if (event.target === dialog.current) dialog.current.close(); }}
        onClose={() => {
          setFigure(null);
          trigger.current?.focus({ preventScroll: true });
        }}>
        {figure && <div>
          <div className="flex items-center justify-between gap-4">
            <h2 id="viewer-label" className="font-semibold">{figure.label}</h2>
            <button type="button" className="rounded border px-3 py-1" onClick={() => dialog.current?.close()}>Close</button>
          </div>
          <Image unoptimized src={figure.src} alt={figure.alt} width={figure.width} height={figure.height} />
          <p>{figure.alt}</p>
          <a href={figure.src}>Open the full-size image</a>
        </div>}
      </dialog>
    </div>
  );
}
