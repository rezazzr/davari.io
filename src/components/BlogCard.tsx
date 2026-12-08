import Link from "next/link";
import type { PostMeta } from "@/lib/posts";
import { formatLongDate } from "@/lib/format";
import { routes } from "@/lib/routes";
import RevealOnScroll from "./RevealOnScroll";

interface BlogCardProps {
  post: PostMeta;
  delay?: number;
}

export default function BlogCard({ post, delay = 0 }: BlogCardProps) {
  return (
    <RevealOnScroll delay={delay}>
      <Link
        href={routes.post(post.slug)}
        className="group block rounded-xl border border-black/5 dark:border-white/5 bg-surface p-6 transition-shadow hover:shadow-md"
      >
        <h2 className="text-lg font-semibold">{post.title}</h2>
        <p className="mt-1 text-sm text-text-muted">
          {formatLongDate(post.date)}
        </p>
        {post.tags.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-2">
            {post.tags.map((tag) => (
              <span
                key={tag}
                className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary"
              >
                {tag}
              </span>
            ))}
          </div>
        )}
        {post.excerpt && (
          <div className="mt-2 grid grid-rows-[0fr] transition-[grid-template-rows] duration-300 ease-out group-hover:grid-rows-[1fr]">
            <p className="overflow-hidden text-sm leading-relaxed text-text-muted">
              {post.excerpt}
              <span className="ml-1 font-medium text-primary">... Read more</span>
            </p>
          </div>
        )}
      </Link>
    </RevealOnScroll>
  );
}
