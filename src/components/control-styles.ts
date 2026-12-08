export const controlBase =
  "inline-flex shrink-0 items-center rounded-md font-medium transition-all active:scale-95";

export const controlVariants = {
  primary:
    "gap-1.5 bg-primary/10 px-3 py-1.5 text-sm text-primary hover:bg-primary/20",
  secondary:
    "gap-1.5 bg-black/5 px-3 py-1.5 text-sm text-text hover:bg-black/10 dark:bg-white/5 dark:hover:bg-white/10",
  solid:
    "gap-1.5 bg-primary px-3 py-1.5 text-sm text-white hover:bg-primary/90",
  info: "gap-1 bg-info/10 px-3 py-1.5 text-sm text-info hover:bg-info/20",
  warning:
    "gap-1 bg-warning/10 px-3 py-1.5 text-sm text-warning hover:bg-warning/20",
  subtle:
    "gap-1 px-2 py-1 text-xs text-text-muted hover:text-text",
} as const;
