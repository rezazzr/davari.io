"use client";

import { useRevealOnScroll } from "@/hooks/useRevealOnScroll";

interface RevealOnScrollProps {
  children: React.ReactNode;
  className?: string;
  delay?: number;
  index?: number;
}

export default function RevealOnScroll({
  children,
  className = "",
  delay,
  index = 0,
}: RevealOnScrollProps) {
  const { ref, isVisible } = useRevealOnScroll();
  const transitionDelay = delay ?? index * 80;

  return (
    <div
      ref={ref}
      className={className}
      style={{
        opacity: isVisible ? 1 : 0,
        transform: isVisible ? "translateY(0)" : "translateY(16px)",
        transition: `opacity 0.5s ease-out ${transitionDelay}ms, transform 0.5s ease-out ${transitionDelay}ms`,
      }}
    >
      {children}
    </div>
  );
}
