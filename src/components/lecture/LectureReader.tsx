"use client";

import { useEffect, useRef, type ReactNode } from "react";

/** Dispatched on document by the "Show all solutions" button. */
export const REVEAL_EVENT = "lecture:reveal";
export type RevealDetail = { open: boolean };

const PENDING = "lecture-pending";
const REVEALED = "lecture-revealed";

function steppers(root: HTMLElement) {
  return Array.from(root.querySelectorAll<HTMLElement>("[data-steps]"));
}

function ownSteps(container: HTMLElement) {
  return Array.from(container.querySelectorAll<HTMLElement>("[data-step]")).filter(
    el => el.closest("[data-steps]") === container
  );
}

function total(container: HTMLElement) {
  return Number(container.dataset.steps) || 1;
}

function current(container: HTMLElement) {
  return Number(container.dataset.current) || 1;
}

function setStep(container: HTMLElement, value: number, scroll = false) {
  const last = total(container);
  const before = current(container);
  const step = Math.min(Math.max(value, 1), last);
  container.dataset.current = String(step);
  let firstNew: HTMLElement | undefined;
  for (const el of ownSteps(container)) {
    const own = Number(el.dataset.step);
    const pending = own > step;
    el.classList.toggle(PENDING, pending);
    const isNew = !pending && own > before;
    el.classList.toggle(REVEALED, isNew);
    if (isNew && !firstNew) firstNew = el;
  }
  const controls = container.querySelector<HTMLElement>(":scope > [data-step-controls]");
  if (controls) {
    controls.hidden = last <= 1;
    const button = (action: string) => controls.querySelector<HTMLButtonElement>(`[data-step-action="${action}"]`);
    const previous = button("previous");
    const next = button("next");
    const all = button("all");
    const focused = document.activeElement;
    if (previous) previous.disabled = step <= 1;
    if (next) next.disabled = step >= last;
    if (all) all.disabled = step >= last;
    const status = controls.querySelector(".lecture-step-status");
    if (status) status.textContent = `Step ${step} of ${last}`;
    // A button that disables itself would drop keyboard focus to the page, so hand it to the other direction.
    if (focused instanceof HTMLButtonElement && focused.disabled && controls.contains(focused)) {
      [next, previous].find(candidate => candidate && !candidate.disabled)?.focus();
    }
  }
  if (scroll && firstNew) {
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    firstNew.scrollIntoView({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
  }
}

function setAnswer(answer: HTMLElement, open: boolean) {
  const body = answer.querySelector<HTMLElement>(":scope > .lecture-answer-body");
  const toggle = answer.querySelector<HTMLButtonElement>(":scope > .lecture-answer-toggle");
  if (!body || !toggle) return;
  answer.dataset.open = String(open);
  body.classList.toggle(PENDING, !open);
  toggle.hidden = false;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "Hide answer" : "Show answer";
}

/**
 * Enhances the server-rendered lecture: solutions are native <details>, while answers and
 * step-by-step reveals start hidden only once this script runs. Without JavaScript, and in
 * print, every step and answer stays visible.
 */
export default function LectureReader({ children }: { children: ReactNode }) {
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = root.current;
    if (!el) return;
    for (const container of steppers(el)) setStep(container, current(container));
    const answers = Array.from(el.querySelectorAll<HTMLElement>("[data-answer]"));
    for (const answer of answers) setAnswer(answer, answer.dataset.open === "true");

    function onClick(event: MouseEvent) {
      if (!(event.target instanceof Element)) return;
      const action = event.target.closest<HTMLButtonElement>("[data-step-action]");
      const container = action?.closest<HTMLElement>("[data-steps]");
      if (action && container) {
        const kind = action.dataset.stepAction;
        if (kind === "next") setStep(container, current(container) + 1, true);
        else if (kind === "previous") setStep(container, current(container) - 1);
        else if (kind === "all") setStep(container, total(container), true);
        return;
      }
      const toggle = event.target.closest<HTMLButtonElement>(".lecture-answer-toggle");
      const answer = toggle?.closest<HTMLElement>("[data-answer]");
      if (answer) setAnswer(answer, answer.dataset.open !== "true");
    }

    function onKeyDown(event: KeyboardEvent) {
      if (!(event.target instanceof Element) || !event.target.closest("[data-step-controls]")) return;
      const container = event.target.closest<HTMLElement>("[data-steps]");
      if (!container || (event.key !== "ArrowRight" && event.key !== "ArrowLeft")) return;
      event.preventDefault();
      setStep(container, current(container) + (event.key === "ArrowRight" ? 1 : -1), event.key === "ArrowRight");
    }

    function onReveal(event: Event) {
      const { open } = (event as CustomEvent<RevealDetail>).detail;
      if (!el) return;
      el.querySelectorAll<HTMLDetailsElement>("details.lecture-solution").forEach(details => { details.open = open; });
      for (const container of steppers(el)) setStep(container, open ? total(container) : 1);
      for (const answer of answers) setAnswer(answer, open);
    }

    // A link to an anchor inside a closed solution or a later step opens it.
    function showTarget() {
      const id = decodeURIComponent(location.hash.slice(1));
      const target = id ? document.getElementById(id) : null;
      if (!target || !el?.contains(target)) return;
      let changed = false;
      for (let node: HTMLElement | null = target; node && node !== el; node = node.parentElement) {
        if (node instanceof HTMLDetailsElement && !node.open) {
          node.open = true;
          changed = true;
        }
        const step = Number(node.dataset.step);
        const container = node.closest<HTMLElement>("[data-steps]");
        if (step && container && step > current(container)) {
          setStep(container, step);
          changed = true;
        }
      }
      if (changed) target.scrollIntoView();
    }

    el.addEventListener("click", onClick);
    el.addEventListener("keydown", onKeyDown);
    document.addEventListener(REVEAL_EVENT, onReveal);
    window.addEventListener("hashchange", showTarget);
    showTarget();
    return () => {
      el.removeEventListener("click", onClick);
      el.removeEventListener("keydown", onKeyDown);
      document.removeEventListener(REVEAL_EVENT, onReveal);
      window.removeEventListener("hashchange", showTarget);
    };
  }, []);

  return (
    <div ref={root} className="lecture-reader">
      {children}
    </div>
  );
}
