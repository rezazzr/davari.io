import type { MetadataRoute } from "next";
import { getAllPosts } from "@/lib/posts";
import { courses } from "@/data/courses";
import { projects } from "@/data/projects";
import { siteConfig } from "@/data/site-config";

export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  const posts = getAllPosts().map((post) => ({
    url: `${siteConfig.url}/blog/${post.slug}`,
    lastModified: new Date(post.date),
  }));

  const staticPages = [
    "",
    "/blog",
    "/publication",
    "/projects",
    ...projects.map(({ reportSlug }) => `/projects/${reportSlug}`),
    "/teaching",
    ...courses.map((course) => course.link),
    "/faq",
    // "/baby",
  ].map((route) => ({
    url: `${siteConfig.url}${route}`,
    lastModified: new Date(),
  }));

  return [...staticPages, ...posts];
}
