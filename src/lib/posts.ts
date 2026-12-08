import { cache } from "react";
import { renderMarkdown } from "./markdown";
import { MarkdownRepository } from "./markdown-repository";

export interface PostMeta {
  slug: string;
  title: string;
  date: string;
  excerpt: string;
  tags: string[];
}

const posts = new MarkdownRepository("posts", [".mdx", ".md"]);

function parseMeta(slug: string, data: Record<string, unknown>): PostMeta {
  const title = typeof data.title === "string" ? data.title : slug;
  const date = typeof data.date === "string" ? data.date : "";
  const excerpt = typeof data.excerpt === "string" ? data.excerpt : "";
  const tags = Array.isArray(data.tags)
    ? data.tags.filter((tag): tag is string => typeof tag === "string")
    : [];

  if (!date) throw new Error(`Post "${slug}" is missing a date`);
  return { slug, title, date, excerpt, tags };
}

export function getAllPosts(): PostMeta[] {
  return posts
    .listSlugs()
    .map((slug) => parseMeta(slug, posts.read(slug).data))
    .sort(
      (a, b) => new Date(b.date).getTime() - new Date(a.date).getTime()
    );
}

export const getPostBySlug = cache(async (slug: string) => {
  const { data, content } = posts.read(slug);
  return {
    meta: parseMeta(slug, data),
    contentHtml: await renderMarkdown(content),
  };
});
