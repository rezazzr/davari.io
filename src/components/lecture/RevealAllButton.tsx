"use client";

import { useEffect, useState } from "react";
import { FaEye, FaEyeSlash } from "react-icons/fa";
import { cx } from "@/lib/class-names";
import { controlBase, controlVariants } from "../control-styles";
import { REVEAL_EVENT, type RevealDetail } from "./LectureReader";

/** Opens or closes every solution, answer and step on the page at once. */
export default function RevealAllButton() {
  const [ready, setReady] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => setReady(true), []);

  function toggle() {
    const next = !open;
    setOpen(next);
    document.dispatchEvent(new CustomEvent<RevealDetail>(REVEAL_EVENT, { detail: { open: next } }));
  }

  return (
    <button
      type="button"
      hidden={!ready}
      aria-pressed={open}
      onClick={toggle}
      className={cx(controlBase, controlVariants.primary)}
    >
      {open ? <FaEyeSlash aria-hidden /> : <FaEye aria-hidden />}
      {open ? "Hide all solutions" : "Show all solutions"}
    </button>
  );
}
