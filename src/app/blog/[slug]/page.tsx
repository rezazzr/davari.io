import type { Metadata } from "next";
import MarkdownArticle from "@/components/MarkdownArticle";
import ArticleReader from "@/components/ArticleReader";
import { getAllPosts, getPostBySlug } from "@/lib/posts";

export function generateStaticParams() {
  const posts = getAllPosts();
  return posts.map((post) => ({ slug: post.slug }));
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ slug: string }>;
}): Promise<Metadata> {
  const { slug } = await params;
  const { meta } = await getPostBySlug(slug);
  return {
    title: meta.title,
    description: meta.excerpt,
    alternates: { canonical: `/blog/${slug}` },
    openGraph: {
      title: `${meta.title} | Reza Davari`,
      description: meta.excerpt,
      type: "article",
      publishedTime: meta.date,
      tags: meta.tags,
      url: `/blog/${slug}`,
      images: [{ url: "/assets/img/reza_profile.png", width: 320, height: 320, alt: meta.title }],
    },
    twitter: {
      card: "summary_large_image",
      title: meta.title,
      description: meta.excerpt,
      images: ["/assets/img/reza_profile.png"],
    },
  };
}

export default async function BlogPostPage({
  params,
}: {
  params: Promise<{ slug: string }>;
}) {
  const { slug } = await params;
  const { meta, contentHtml } = await getPostBySlug(slug);
  return (
    <ArticleReader key={slug} blog>
    <MarkdownArticle title={meta.title} contentHtml={contentHtml}>
      <div className="mt-3 flex flex-wrap items-center gap-3 text-sm text-text-muted">
        <time>
          {new Date(meta.date).toLocaleDateString("en-US", {
            year: "numeric",
            month: "long",
            day: "numeric",
          })}
        </time>
        {meta.tags.length > 0 && (
          <div className="flex gap-2">
            {meta.tags.map((tag) => (
              <span
                key={tag}
                className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary"
              >
                {tag}
              </span>
            ))}
          </div>
        )}
      </div>
      {meta.excerpt && (
        <blockquote className="mt-4 border-l-4 border-primary/30 pl-4 italic text-text-muted">
          {meta.excerpt}
        </blockquote>
      )}
    </MarkdownArticle>
    </ArticleReader>
  );
}
