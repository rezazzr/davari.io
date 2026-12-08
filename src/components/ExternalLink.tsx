import type { AnchorHTMLAttributes } from "react";

type ExternalLinkProps = AnchorHTMLAttributes<HTMLAnchorElement>;

export default function ExternalLink({
  children,
  rel,
  ...props
}: ExternalLinkProps) {
  return (
    <a
      {...props}
      target="_blank"
      rel={rel ? `noopener noreferrer ${rel}` : "noopener noreferrer"}
    >
      {children}
    </a>
  );
}
