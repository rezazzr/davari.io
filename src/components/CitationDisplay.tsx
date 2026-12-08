"use client";

import { useMemo } from "react";
import { useTheme } from "@/hooks/useTheme";
import { parseBibtex } from "@/lib/bibtex";

interface CitationDisplayProps {
  citation: string;
}

export default function CitationDisplay({ citation }: CitationDisplayProps) {
  const { isDark } = useTheme();

  const parsed = useMemo(() => parseBibtex(citation), [citation]);

  const fields = parsed?.fields ?? [];
  const maxKeyLen = Math.max(0, ...fields.map(([key]) => key.length));

  const colors = useMemo(
    () => ({
      type: isDark ? "#60a5fa" : "#2563eb",
      citeKey: isDark ? "#22d3ee" : "#0891b2",
      key: isDark ? "#fbbf24" : "#d97706",
      punct: isDark ? "rgba(255,255,255,0.5)" : "rgba(0,0,0,0.45)",
      value: isDark ? "rgba(255,255,255,0.85)" : "rgba(0,0,0,0.8)",
    }),
    [isDark]
  );

  if (!parsed) return <pre className="whitespace-pre-wrap">{citation}</pre>;

  const { type, key } = parsed;

  return (
    <pre className="whitespace-pre-wrap text-xs leading-relaxed">
      <span style={{ color: colors.type }}>@{type}</span>
      <span style={{ color: colors.punct }}>{"{"}</span>
      <span style={{ color: colors.citeKey }}>{key}</span>
      <span style={{ color: colors.punct }}>{","}</span>
      {"\n"}
      {fields.map(([fieldKey, value], idx) => (
        <span key={idx}>
          {"  "}
          <span style={{ color: colors.key }}>{fieldKey.padEnd(maxKeyLen)}</span>
          <span style={{ color: colors.punct }}>{" = "}</span>
          <span style={{ color: colors.punct }}>{"{"}</span>
          <span style={{ color: colors.value }}>{value}</span>
          <span style={{ color: colors.punct }}>{"}"}</span>
          {idx < fields.length - 1 && <span style={{ color: colors.punct }}>,</span>}
          {"\n"}
        </span>
      ))}
      <span style={{ color: colors.punct }}>{"}"}</span>
    </pre>
  );
}
