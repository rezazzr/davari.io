import type { Metadata } from "next";
import { notFound } from "next/navigation";
import {
  CourseResources,
  SubmissionInstructions,
} from "@/components/CourseDetails";
import PageHeader from "@/components/PageHeader";
import { courses, getCourseBySlug } from "@/data/courses";
import { createPageMetadata } from "@/lib/metadata";
import { routes } from "@/lib/routes";

export const dynamicParams = false;

type CoursePageProps = { params: Promise<{ slug: string }> };

export function generateStaticParams() {
  return courses.map((course) => ({ slug: course.slug }));
}

export async function generateMetadata({
  params,
}: CoursePageProps): Promise<Metadata> {
  const { slug } = await params;
  const course = getCourseBySlug(slug);
  if (!course) notFound();
  return createPageMetadata({
    title: course.name,
    description: `${course.lectures.length} interactive tutorial lectures from ${course.name}, ${course.university}, ${course.term}.`,
    path: routes.course(course.slug),
  });
}

export default async function CoursePage({ params }: CoursePageProps) {
  const { slug } = await params;
  const course = getCourseBySlug(slug);
  if (!course) notFound();

  return (
    <div>
      <PageHeader title={course.name}>
        {course.university} &middot; {course.term} &middot; {course.lectures.length} lectures
      </PageHeader>
      <CourseResources course={course} />
      <SubmissionInstructions
        hasProgrammingAssignments={course.hasProgrammingAssignments}
      />
    </div>
  );
}
