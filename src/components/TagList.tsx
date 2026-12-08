import { cx } from "@/lib/class-names";

interface TagListProps {
  tags: readonly string[];
  className?: string;
}

export default function TagList({ tags, className }: TagListProps) {
  if (tags.length === 0) return null;

  return (
    <div className={cx("flex flex-wrap gap-2", className)}>
      {tags.map((tag) => (
        <span
          key={tag}
          className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary"
        >
          {tag}
        </span>
      ))}
    </div>
  );
}
