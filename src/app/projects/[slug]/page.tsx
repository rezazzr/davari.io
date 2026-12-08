import Link from "next/link";
import { notFound } from "next/navigation";
import Image from "next/image";
import ArticlePage from "@/components/ArticlePage";
import { getProjectByReportSlug, projects } from "@/data/projects";
import { createPageMetadata } from "@/lib/metadata";
import { getReportBySlug } from "@/lib/reports";
import { routes } from "@/lib/routes";

export const dynamicParams = false;

export function generateStaticParams() {
  return projects.map(({ reportSlug }) => ({ slug: reportSlug }));
}

type ReportPageProps = { params: Promise<{ slug: string }> };

export async function generateMetadata({ params }: ReportPageProps) {
  const { slug } = await params;
  if (!getProjectByReportSlug(slug)) notFound();
  const { title, description } = await getReportBySlug(slug);
  return createPageMetadata({
    title,
    description,
    path: routes.project(slug),
  });
}

export default async function ProjectReportPage({ params }: ReportPageProps) {
  const { slug } = await params;
  const project = getProjectByReportSlug(slug);
  if (!project) notFound();
  const { title, description, contentHtml } = await getReportBySlug(slug);

  return (
    <ArticlePage
      key={slug}
      title={title}
      lead={description}
      contentHtml={contentHtml}
      invitation={
        project.invitation && (
          <a className="figure-invitation" href={project.invitation.href}>
            <Image
              src={project.invitation.image}
              alt=""
              width={100}
              height={75}
              loading="lazy"
            />
            {project.invitation.label}
          </a>
        )
      }
    >
      <Link
        className="mt-3 inline-block text-sm text-primary hover:underline"
        href={routes.projects}
      >
        All projects
      </Link>
    </ArticlePage>
  );
}
