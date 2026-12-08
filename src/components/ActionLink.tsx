import Link from "next/link";
import type { AnchorHTMLAttributes, ReactNode } from "react";
import { cx } from "@/lib/class-names";
import { controlBase, controlVariants } from "./control-styles";

interface ActionLinkProps
  extends Omit<AnchorHTMLAttributes<HTMLAnchorElement>, "href"> {
  href: string;
  children: ReactNode;
  variant?: "primary" | "secondary" | "solid";
}

export default function ActionLink({
  href,
  children,
  variant = "primary",
  className,
  ...props
}: ActionLinkProps) {
  const classes = cx(
    controlBase,
    "justify-center",
    controlVariants[variant],
    className
  );
  const external = /^https?:\/\//.test(href);
  const opensNewTab = external || props.target === "_blank";
  const target = opensNewTab ? "_blank" : props.target;
  const rel = opensNewTab
    ? ["noopener", "noreferrer", props.rel].filter(Boolean).join(" ")
    : props.rel;
  const anchorProps = { ...props, target, rel };

  if (external || opensNewTab || href.startsWith("#")) {
    return (
      <a {...anchorProps} href={href} className={classes}>
        {children}
      </a>
    );
  }

  return (
    <Link {...anchorProps} href={href} className={classes}>
      {children}
    </Link>
  );
}
