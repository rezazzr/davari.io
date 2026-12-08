"use client";

import { useEffect, useRef } from "react";
import Image from "next/image";
import type { TimelineItem, TimelineOrganization } from "@/types/timeline";
import { siteAssets } from "@/lib/routes";
import ExternalLink from "./ExternalLink";

interface TimelineProps {
  title: string;
  items: TimelineItem[];
}

function OrganizationLogos({
  organizations,
}: {
  organizations: readonly TimelineOrganization[];
}) {
  return (
    <div className="flex shrink-0 gap-2">
      {organizations.map((organization) => (
        <ExternalLink key={organization.href} href={organization.href}>
          <span className="inline-block rounded dark:bg-background-light dark:p-1">
            <Image
              src={siteAssets.image(organization.logo)}
              alt={organization.name}
              width={36}
              height={36}
              className="rounded"
            />
          </span>
        </ExternalLink>
      ))}
    </div>
  );
}

function OrganizationNames({
  organizations,
}: {
  organizations: readonly TimelineOrganization[];
}) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-2">
      {organizations.map((organization, index) => (
        <span key={organization.href} className="contents">
          {index > 0 && <span className="text-text-muted">&amp;</span>}
          <ExternalLink
            href={organization.href}
            className="font-semibold hover:text-primary"
          >
            {organization.name}
          </ExternalLink>
        </span>
      ))}
    </div>
  );
}

export default function Timeline({ title, items }: TimelineProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const entries = container.querySelectorAll<HTMLElement>("[data-timeline-entry]");
    const line = container.querySelector<HTMLElement>("[data-timeline-line]");

    const observer = new IntersectionObserver(
      (observed) => {
        observed.forEach((entry) => {
          if (entry.isIntersecting) {
            (entry.target as HTMLElement).style.opacity = "1";
            (entry.target as HTMLElement).style.transform = "translateX(0)";
          }
        });
      },
      { threshold: 0.15, rootMargin: "0px 0px -50px 0px" }
    );

    entries.forEach((el) => {
      el.style.opacity = "0";
      el.style.transform = "translateX(-12px)";
      el.style.transition = "opacity 0.5s ease-out, transform 0.5s ease-out";
      observer.observe(el);
    });

    const lineObserver = new IntersectionObserver(
      (observed) => {
        observed.forEach((entry) => {
          if (entry.isIntersecting && line) {
            line.style.transform = "scaleY(1)";
          }
        });
      },
      { threshold: 0.05 }
    );

    if (line) {
      line.style.transformOrigin = "top";
      line.style.transform = "scaleY(0)";
      line.style.transition = "transform 1.2s ease-out";
      lineObserver.observe(line);
    }

    return () => {
      observer.disconnect();
      lineObserver.disconnect();
    };
  }, []);

  return (
    <section ref={containerRef}>
      <h2 className="mb-6 text-xl font-bold">{title}</h2>
      <div className="relative space-y-6">
        <div
          data-timeline-line
          className="absolute bottom-0 left-0 top-0 w-0.5 bg-primary/30"
        />

        {items.map((item, index) => (
          <div
            key={`${item.organizations[0].name}-${item.period}-${index}`}
            data-timeline-entry
            className="relative pl-6"
          >
            <div className="absolute -left-[3px] top-1 h-2 w-2 rounded-full bg-primary ring-2 ring-background" />

            <div className="flex items-center gap-3">
              <OrganizationLogos organizations={item.organizations} />

              <div className="min-w-0 flex-1">
                <OrganizationNames organizations={item.organizations} />
                {item.role && (
                  <p className="text-sm font-medium text-primary">{item.role}</p>
                )}
                <p className="text-xs text-text-muted">{item.period}</p>
              </div>
            </div>

            <div
              className="mt-1 text-sm text-text-muted [&_a]:text-primary [&_a]:underline [&_li]:ml-4 [&_li]:list-disc [&_ul]:mt-1"
              dangerouslySetInnerHTML={{ __html: item.description }}
            />
          </div>
        ))}
      </div>
    </section>
  );
}
