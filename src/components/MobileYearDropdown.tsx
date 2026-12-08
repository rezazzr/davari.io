"use client";

import { useState } from "react";
import { routes } from "@/lib/routes";

interface MobileYearDropdownProps {
  years: number[];
}

export default function MobileYearDropdown({ years }: MobileYearDropdownProps) {
  const [isOpen, setIsOpen] = useState(false);

  const handleSelect = (year: number) => {
    const element = document.getElementById(routes.year(year));
    if (element) {
      element.scrollIntoView({ behavior: "smooth" });
      setIsOpen(false);
    }
  };

  return (
    <div className="relative lg:hidden">
      <button
        onClick={() => setIsOpen((prev) => !prev)}
        className="px-4 py-2 rounded-full text-sm font-medium transition-all duration-200 border border-primary text-primary"
      >
        Jump to year ▼
      </button>

      {isOpen && (
        <div
          className="absolute top-full mt-2 left-0 bg-surface border border-primary rounded-lg shadow-lg z-20"
        >
          {years.map((year) => (
            <button
              key={year}
              onClick={() => handleSelect(year)}
              className="w-full text-left px-4 py-2 text-sm text-primary hover:bg-primary/10 first:rounded-t-lg last:rounded-b-lg transition-colors"
            >
              {year}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
