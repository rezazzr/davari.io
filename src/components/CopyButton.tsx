"use client";

import { useState, useCallback, useRef, useEffect } from "react";
import { FaRegCopy, FaCheck } from "react-icons/fa";

interface CopyButtonProps {
  /** the text copied to the clipboard */
  value: string;
  /** optional context for the accessible label, e.g. "Zelle email" */
  label?: string;
  text?: string;
  variant?: "primary" | "subtle";
  className?: string;
}

const variantClasses = {
  primary:
    "gap-1.5 bg-primary/10 px-3 py-1.5 text-sm text-primary hover:bg-primary/20",
  subtle: "gap-1 px-2 py-1 text-xs text-text-muted hover:text-text",
} as const;

export default function CopyButton({
  value,
  label,
  text = "Copy",
  variant = "primary",
  className = "",
}: CopyButtonProps) {
  const [copied, setCopied] = useState(false);
  const [manual, setManual] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  useEffect(() => () => clearTimeout(timerRef.current), []);

  const handleCopy = useCallback(async () => {
    if (!navigator.clipboard) {
      setManual(true);
      return;
    }
    try {
      await navigator.clipboard.writeText(value);
    } catch (error) {
      if (!(error instanceof DOMException)) throw error;
      setManual(true);
      return;
    }
    setManual(false);
    setCopied(true);
    clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => setCopied(false), 2000);
  }, [value]);

  const iconSize = variant === "subtle" ? 12 : 13;

  return (
    <>
    <button
      type="button"
      onClick={handleCopy}
      aria-label={copied ? "Copied to clipboard" : `Copy ${label ?? value}`}
      className={`inline-flex shrink-0 items-center rounded-md font-medium transition-all active:scale-95 ${variantClasses[variant]} ${className}`}
    >
      {copied ? (
        <FaCheck
          size={iconSize}
          className={variant === "subtle" ? "text-green-500" : undefined}
        />
      ) : (
        <FaRegCopy size={iconSize} />
      )}
      {copied ? (variant === "subtle" ? "Copied" : "Copied!") : text}
    </button>
    {manual && <label className="text-sm">Clipboard unavailable. Copy manually:
      <input className="ml-1 max-w-full rounded border p-1" readOnly value={value} onFocus={event => event.target.select()} />
    </label>}
    </>
  );
}
