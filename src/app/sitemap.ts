import type { MetadataRoute } from "next";
import { getAllPosts } from "@/lib/posts";
import { courses } from "@/data/courses";
import { projects } from "@/data/projects";
import { siteConfig } from "@/data/site-config";
import { routes } from "@/lib/routes";

export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  const posts = getAllPosts().map((post) => ({
    url: `${siteConfig.url}${routes.post(post.slug)}`,
    lastModified: new Date(post.date),
  }));

  const staticPages = [
    routes.home,
    routes.blog,
    routes.publication,
    routes.projects,
    ...projects.map(({ reportSlug }) => routes.project(reportSlug)),
    routes.teaching,
    ...courses.flatMap((course) => [
      routes.course(course.slug),
      ...course.lectures.map((lecture) => routes.lecture(course.slug, lecture.slug)),
    ]),
    routes.faq,
  ].map((route) => ({
    url: `${siteConfig.url}${route}`,
    lastModified: new Date(),
  }));

  return [...staticPages, ...posts];
}
