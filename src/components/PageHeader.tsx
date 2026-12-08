import type { ReactNode } from "react";

interface PageHeaderProps {
  title: string;
  children?: ReactNode;
}

export default function PageHeader({ title, children }: PageHeaderProps) {
  return (
    <header>
      <h1 className="text-2xl font-bold text-heading">{title}</h1>
      {children && (
        <p className="mt-2 text-sm text-text-muted">{children}</p>
      )}
    </header>
  );
}
