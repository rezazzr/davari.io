import Link from "next/link";
import type { AnchorHTMLAttributes, ReactNode } from "react";
import { cx } from "@/lib/class-names";

const variants = {
  primary:
    "bg-primary/10 text-primary hover:bg-primary/20 dark:hover:bg-primary/20",
  secondary:
    "bg-black/5 text-text hover:bg-black/10 dark:bg-white/5 dark:hover:bg-white/10",
  solid: "bg-primary text-white hover:bg-primary/90",
} as const;

interface ActionLinkProps
  extends Omit<AnchorHTMLAttributes<HTMLAnchorElement>, "href"> {
  href: string;
  children: ReactNode;
  variant?: keyof typeof variants;
}

export default function ActionLink({
  href,
  children,
  variant = "primary",
  className,
  ...props
}: ActionLinkProps) {
  const classes = cx(
    "inline-flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-all active:scale-95",
    variants[variant],
    className
  );
  const external = /^https?:\/\//.test(href);
  const targetProps = external
    ? { target: "_blank", rel: "noopener noreferrer" }
    : {};

  if (external) {
    return (
      <a {...props} {...targetProps} href={href} className={classes}>
        {children}
      </a>
    );
  }

  return (
    <Link {...props} href={href} className={classes}>
      {children}
    </Link>
  );
}
