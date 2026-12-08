import type { ReactNode } from "react";
import { cx } from "@/lib/class-names";

interface SurfaceCardProps {
  children: ReactNode;
  className?: string;
  interactive?: boolean;
}

export default function SurfaceCard({
  children,
  className,
  interactive = true,
}: SurfaceCardProps) {
  return (
    <div
      className={cx(
        "rounded-xl border border-black/5 bg-surface dark:border-white/5",
        interactive &&
          "shadow-sm transition-all duration-200 ease-out hover:-translate-y-0.5 hover:border-primary/35 hover:shadow-lg dark:hover:border-primary/35 dark:hover:shadow-black/30",
        className
      )}
    >
      {children}
    </div>
  );
}
