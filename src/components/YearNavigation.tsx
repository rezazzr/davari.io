"use client";

import { useState, useEffect } from "react";
import { routes } from "@/lib/routes";

interface YearNavigationProps {
  years: number[];
}

export default function YearNavigation({ years }: YearNavigationProps) {
  const [activeYear, setActiveYear] = useState<number | null>(null);

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const year = Number(entry.target.id.replace("year-", ""));
            if (!Number.isNaN(year)) setActiveYear(year);
          }
        }
      },
      { rootMargin: "-50px 0px -66% 0px" }
    );

    for (const year of years) {
      const element = document.getElementById(routes.year(year));
      if (element) observer.observe(element);
    }

    return () => observer.disconnect();
  }, [years]);

  const handleKeyDown = (e: React.KeyboardEvent, index: number) => {
    let nextIndex = index;
    if (e.key === "ArrowDown") nextIndex = Math.min(index + 1, years.length - 1);
    else if (e.key === "ArrowUp") nextIndex = Math.max(index - 1, 0);
    else if (e.key === "Home") nextIndex = 0;
    else if (e.key === "End") nextIndex = years.length - 1;
    else return;

    e.preventDefault();
    const links = e.currentTarget.parentElement?.querySelectorAll("a");
    (links?.[nextIndex] as HTMLElement)?.focus();
  };

  return (
    <aside className="hidden lg:flex flex-col gap-4 sticky top-8 h-fit">
      <div className="text-xs font-semibold text-text-muted uppercase tracking-wider" id="year-nav-label">
        Years
      </div>
      <nav className="flex flex-col gap-1" role="navigation" aria-labelledby="year-nav-label">
        {years.map((year, i) => (
          <a
            key={year}
            href={`#${routes.year(year)}`}
            onKeyDown={(e) => handleKeyDown(e, i)}
            className={`py-1.5 px-3 rounded-md text-sm transition-colors ${
              activeYear === year
                ? "bg-primary/10 text-primary font-semibold"
                : "text-text-muted hover:text-text hover:bg-black/5 dark:hover:bg-white/5"
            }`}
          >
            {year}
          </a>
        ))}
      </nav>
    </aside>
  );
}
