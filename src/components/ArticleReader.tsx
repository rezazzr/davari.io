"use client";

import Image from "next/image";
import { useEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import CopyButton from "./CopyButton";
import ArticleTools from "./reading/ArticleTools";

interface SelectedFigure {
  src: string;
  label: string;
  permalink: string;
  alt: string;
  caption: HTMLElement;
  lightBacking: boolean;
  width: number;
  height: number;
}

export default function ArticleReader({ children, blog = false }: { children: ReactNode; blog?: boolean }) {
  const reader = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLAnchorElement>(null);
  const caption = useRef<HTMLDivElement>(null);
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
      closedForScreen = Array.from(reader.current?.querySelectorAll<HTMLDetailsElement>(".prose details:not(.reading-tool, [open])") ?? []);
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
    if (!figure) return;
    const copy = figure.caption.cloneNode(true);
    if (copy instanceof HTMLElement) {
      for (const link of copy.querySelectorAll("a[data-tool-target]")) link.replaceWith(link.textContent);
      caption.current?.replaceChildren(...copy.childNodes);
    }
    dialog.current?.showModal();
  }, [figure]);

  function openFigure(event: MouseEvent<HTMLDivElement>) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (!(event.target instanceof Element) || typeof dialog.current?.showModal !== "function") return;
    const link = event.target.closest<HTMLAnchorElement>("figure > a");
    const img = link?.querySelector("img");
    const original = link?.parentElement;
    const visibleCaption = original?.querySelector("figcaption");
    if (!link || !img || !original?.id || !visibleCaption) return;
    event.preventDefault();
    trigger.current = link;
    const permalink = new URL(location.pathname, location.origin);
    permalink.hash = original.id;
    setFigure({
      src: link.pathname,
      label: original.id.replace(/^figure-(\d+)$/, "Figure $1"), permalink: permalink.href,
      alt: img.alt.trim() === visibleCaption.textContent.trim() ? "" : img.alt,
      caption: visibleCaption, lightBacking: original.classList.contains("diagram-plate"),
      width: Number(img.getAttribute("width")), height: Number(img.getAttribute("height")),
    });
  }

  return (
    <div className={`article-reader ${blog ? "blog-article" : "project-report"}`} ref={reader} onClick={openFigure}>
      {children}
      <ArticleTools reader={reader} />
      <dialog ref={dialog} className="figure-viewer" aria-labelledby="viewer-label"
        onClick={event => {
          if (event.target === event.currentTarget ||
            (event.target instanceof Element && event.target.closest('.viewer-caption a[href^="#"]'))) {
            event.currentTarget.close();
          }
        }}
        onClose={() => {
          setFigure(null);
          trigger.current?.focus({ preventScroll: true });
        }}>
        {figure && <div>
          <div className="flex items-center justify-between gap-4">
            <h2 id="viewer-label" className="font-semibold">{figure.label}</h2>
            <button type="button" className="rounded border px-3 py-1" onClick={() => dialog.current?.close()}>Close</button>
          </div>
          <Image unoptimized className={figure.lightBacking ? "diagram-plate" : undefined} src={figure.src} alt={figure.alt} width={figure.width} height={figure.height} />
          <div className="viewer-caption" ref={caption} />
          <div className="mt-3 flex flex-wrap items-center gap-4">
            <a href={figure.src}>Open the full-size image</a>
            <CopyButton value={figure.permalink} label="link to this figure" text="Copy link to this figure" />
          </div>
        </div>}
      </dialog>
    </div>
  );
}
