import type { Metadata } from "next";
import { notFound } from "next/navigation";
import {
  CourseResources,
  SubmissionInstructions,
} from "@/components/CourseDetails";
import PageHeader from "@/components/PageHeader";
import { courses, getCourseBySlug } from "@/data/courses";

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
  return { title: course.name };
}

export default async function CoursePage({ params }: CoursePageProps) {
  const { slug } = await params;
  const course = getCourseBySlug(slug);
  if (!course) notFound();

  return (
    <div>
      <PageHeader title={course.name} />
      <SubmissionInstructions
        hasProgrammingAssignments={course.hasProgrammingAssignments}
      />
      <CourseResources course={course} />
    </div>
  );
}
