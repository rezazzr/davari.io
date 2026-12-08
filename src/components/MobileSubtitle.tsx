"use client";

import { siteConfig } from "@/data/site-config";
import { useScrollPast } from "@/hooks/useScrollPast";

export default function MobileSubtitle() {
  const isVisible = !useScrollPast(20);

  return (
    <div
      className={`sticky top-16 z-40 bg-surface px-4 py-3 border-b border-black/10 dark:border-white/10 dark:bg-surface md:hidden transition-all duration-300 ease-out ${
        isVisible
          ? "opacity-100 translate-y-0"
          : "opacity-0 -translate-y-2 pointer-events-none"
      }`}
    >
      <p className="text-xs text-text-muted leading-relaxed">
        {siteConfig.owner.bio}
      </p>
    </div>
  );
}
