import { getAllPosts } from "@/lib/posts";
import BlogCard from "@/components/BlogCard";
import PageHeader from "@/components/PageHeader";
import RevealList from "@/components/RevealList";
import { createPageMetadata } from "@/lib/metadata";

export const metadata = createPageMetadata({
  title: "Blog",
  description: "Reza's blog posts.",
  path: "/blog",
});

export default function BlogPage() {
  const posts = getAllPosts();

  return (
    <div>
      <PageHeader title="Blog" />

      <div className="mt-8 space-y-6">
        <RevealList>
          {posts.map((post) => (
            <BlogCard key={post.slug} post={post} />
          ))}
        </RevealList>

        {posts.length === 0 && (
          <p className="text-text-muted">No posts yet.</p>
        )}
      </div>
    </div>
  );
}
