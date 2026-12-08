import { notFound } from "next/navigation";
import ArticleReader from "@/components/ArticleReader";
import MarkdownArticle from "@/components/MarkdownArticle";
import { LectureActions, LectureEyebrow, LecturePager } from "@/components/lecture/LectureChrome";
import LectureReader from "@/components/lecture/LectureReader";
import { courses, getCourseBySlug, getLecture, lectureNeighbours } from "@/data/courses";
import { getLectureContent } from "@/lib/lectures";
import { createPageMetadata } from "@/lib/metadata";
import { routes } from "@/lib/routes";

export const dynamicParams = false;

type LecturePageProps = { params: Promise<{ slug: string; lecture: string }> };

export function generateStaticParams() {
  return courses.flatMap((course) =>
    course.lectures.map((lecture) => ({ slug: course.slug, lecture: lecture.slug }))
  );
}

async function resolve(params: LecturePageProps["params"]) {
  const { slug, lecture: lectureSlug } = await params;
  const course = getCourseBySlug(slug);
  const lecture = course && getLecture(course, lectureSlug);
  if (!course || !lecture) notFound();
  return { course, lecture };
}

export async function generateMetadata({ params }: LecturePageProps) {
  const { course, lecture } = await resolve(params);
  return createPageMetadata({
    title: `Lecture ${lecture.number}: ${lecture.title} · ${course.code}`,
    description: lecture.summary,
    path: routes.lecture(course.slug, lecture.slug),
  });
}

export default async function LecturePage({ params }: LecturePageProps) {
  const { course, lecture } = await resolve(params);
  const content = await getLectureContent(course.slug, lecture.slug);
  const { previous, next } = lectureNeighbours(course, lecture);

  return (
    <ArticleReader key={`${course.slug}/${lecture.slug}`}>
      <LectureReader>
        <MarkdownArticle
          eyebrow={<LectureEyebrow course={course} lecture={lecture} previous={previous} next={next} />}
          title={lecture.title}
          lead={lecture.summary}
          contentHtml={content.contentHtml}
        >
          <LectureActions content={content} />
        </MarkdownArticle>
      </LectureReader>
      <LecturePager course={course} previous={previous} next={next} />
    </ArticleReader>
  );
}
