import Link from "next/link";
import { courses } from "@/data/courses";
import SurfaceCard from "@/components/SurfaceCard";
import RevealOnScroll from "@/components/RevealOnScroll";
import PageHeader from "@/components/PageHeader";
import { routes } from "@/lib/routes";
import { createPageMetadata } from "@/lib/metadata";

export const metadata = createPageMetadata({
  title: "Teaching",
  description: "Courses and teaching materials.",
  path: "/teaching",
});

export default function TeachingPage() {
  return (
    <div>
      <PageHeader title="Teaching" />

      <div className="mt-8 space-y-4">
        {courses.map((course, i) => (
          <RevealOnScroll key={course.slug} index={i}>
            <SurfaceCard>
              <Link
                href={routes.course(course.slug)}
                className="block p-6"
              >
                <h2 className="font-semibold text-primary">{course.name}</h2>
                <p className="mt-1 text-sm text-text-muted">
                  {course.university} &middot; {course.term} &middot; {course.lectures.length} lectures
                </p>
              </Link>
            </SurfaceCard>
          </RevealOnScroll>
        ))}
      </div>
    </div>
  );
}
