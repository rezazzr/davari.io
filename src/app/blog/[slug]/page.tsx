import ArticlePage from "@/components/ArticlePage";
import TagList from "@/components/TagList";
import { formatLongDate } from "@/lib/format";
import { createArticleMetadata } from "@/lib/metadata";
import { getAllPosts, getPostBySlug } from "@/lib/posts";
import { routes } from "@/lib/routes";

export const dynamicParams = false;

export function generateStaticParams() {
  const posts = getAllPosts();
  return posts.map((post) => ({ slug: post.slug }));
}

type BlogPostPageProps = { params: Promise<{ slug: string }> };

export async function generateMetadata({ params }: BlogPostPageProps) {
  const { slug } = await params;
  const { meta } = await getPostBySlug(slug);
  return createArticleMetadata({
    title: meta.title,
    description: meta.excerpt,
    path: routes.post(slug),
    publishedTime: meta.date,
    tags: meta.tags,
  });
}

export default async function BlogPostPage({ params }: BlogPostPageProps) {
  const { slug } = await params;
  const { meta, contentHtml } = await getPostBySlug(slug);
  return (
    <ArticlePage key={slug} blog title={meta.title} contentHtml={contentHtml}>
      <div className="mt-3 flex flex-wrap items-center gap-3 text-sm text-text-muted">
        <time dateTime={meta.date}>{formatLongDate(meta.date)}</time>
        <TagList tags={meta.tags} />
      </div>
      {meta.excerpt && (
        <blockquote className="mt-4 border-l-4 border-primary/30 pl-4 italic text-text-muted">
          {meta.excerpt}
        </blockquote>
      )}
    </ArticlePage>
  );
}
