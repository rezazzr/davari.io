import Link from "next/link";
import type { PostMeta } from "@/lib/posts";
import { formatLongDate } from "@/lib/format";
import { routes } from "@/lib/routes";
import TagList from "./TagList";

interface BlogCardProps {
  post: PostMeta;
}

export default function BlogCard({ post }: BlogCardProps) {
  return (
    <Link
        href={routes.post(post.slug)}
        className="group block rounded-xl border border-black/5 dark:border-white/5 bg-surface p-6 transition-shadow hover:shadow-md"
      >
        <h2 className="text-lg font-semibold">{post.title}</h2>
        <p className="mt-1 text-sm text-text-muted">
          {formatLongDate(post.date)}
        </p>
        <TagList tags={post.tags} className="mt-2" />
        {post.excerpt && (
          <div className="mt-2 grid grid-rows-[0fr] transition-[grid-template-rows] duration-300 ease-out group-hover:grid-rows-[1fr]">
            <p className="overflow-hidden text-sm leading-relaxed text-text-muted">
              {post.excerpt}
              <span className="ml-1 font-medium text-primary">... Read more</span>
            </p>
          </div>
        )}
    </Link>
  );
}
