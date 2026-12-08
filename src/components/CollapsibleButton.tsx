import { cx } from "@/lib/class-names";
import { controlBase, controlVariants } from "./control-styles";

interface CollapsibleButtonProps {
  buttonLabel: string;
  variant?: "info" | "warning" | "primary";
  isOpen: boolean;
  onClick: () => void;
}

export default function CollapsibleButton({
  buttonLabel,
  variant = "info",
  isOpen,
  onClick,
}: CollapsibleButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-expanded={isOpen}
      className={cx(
        controlBase,
        "mr-2 mt-2",
        controlVariants[variant],
        isOpen && "ring-2 ring-current/30"
      )}
    >
      {buttonLabel}
    </button>
  );
}
