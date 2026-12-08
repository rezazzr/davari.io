import { projects } from "@/data/projects";
import ProjectCard from "@/components/ProjectCard";
import RevealOnScroll from "@/components/RevealOnScroll";
import PageHeader from "@/components/PageHeader";
import { createPageMetadata } from "@/lib/metadata";

export const metadata = createPageMetadata({
  title: "Projects",
  description: "Selected projects by Reza Davari.",
  path: "/projects",
});

export default function ProjectsPage() {
  return (
    <div>
      <PageHeader title="Selected Projects" />

      <div className="mt-8 space-y-8">
        {projects.map((project, i) =>
          i < 2 ? (
            <ProjectCard key={project.name} project={project} priority />
          ) : (
            <RevealOnScroll key={project.name}>
              <ProjectCard project={project} />
            </RevealOnScroll>
          )
        )}
      </div>
    </div>
  );
}
