import type { ReactNode } from "react";

interface SurfaceCardProps {
  children: ReactNode;
  className?: string;
}

export default function SurfaceCard({ children, className = "" }: SurfaceCardProps) {
  return (
    <div
      className={`rounded-xl border border-black/5 dark:border-white/5 bg-surface shadow-sm transition-all duration-200 ease-out hover:-translate-y-0.5 hover:border-primary/35 hover:shadow-lg dark:hover:border-primary/35 dark:hover:shadow-black/30 ${className}`}
    >
      {children}
    </div>
  );
}
