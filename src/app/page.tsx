import Image from "next/image";
import { siteConfig } from "@/data/site-config";
import { careers } from "@/data/careers";
import { education } from "@/data/education";
import { teachingExp } from "@/data/teaching-exp";
import SkillsRadarChart from "@/components/SkillsRadarChart";
import Timeline from "@/components/Timeline";
import ParticleNetwork from "@/components/ParticleNetwork";
import RevealOnScroll from "@/components/RevealOnScroll";
import ExternalLink from "@/components/ExternalLink";
import { siteAssets } from "@/lib/routes";

export default function HomePage() {
  return (
    <div className="space-y-12">
      <div className="grid grid-cols-1 items-center gap-x-12 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <div className="relative max-w-full justify-self-center">
          <ParticleNetwork />
          <Image
            src={siteAssets.portrait}
            alt={siteConfig.owner.name}
            width={320}
            height={320}
            className="rounded-2xl"
            priority
          />
        </div>

        <RevealOnScroll className="mt-6 lg:col-span-full">
          <h2 className="text-xl font-bold">About</h2>
          <p className="mt-2 leading-relaxed text-text-muted">
            I am a Senior Applied Scientist at{" "}
            <ExternalLink href="https://www.microsoft.com" className="text-primary hover:underline">Microsoft</ExternalLink>,
            working on the Office Word team 🤖 My focus is on building agentic
            systems that are better at personalization, context management, and
            tool use. I also research multimodal evaluation methods and design
            benchmarks for agentic flows, drawing on continual learning
            techniques to keep improving the system.
          </p>
          <p className="mt-3 leading-relaxed text-text-muted">
            Before Microsoft, I did my PhD at{" "}
            <ExternalLink href="https://mila.quebec" className="text-primary hover:underline">Mila</ExternalLink> and{" "}
            <ExternalLink href="https://www.concordia.ca" className="text-primary hover:underline">Concordia University</ExternalLink>,
            where I studied continual, federated, and self-supervised learning
            for NLP and Computer Vision 📚 under the supervision of{" "}
            <ExternalLink href="http://eugenium.github.io/" className="text-primary hover:underline">Dr. Eugene Belilovsky</ExternalLink>.
          </p>
          <p className="mt-3 leading-relaxed text-text-muted">
            Outside of work, I am an avid sourdough baker 🍞 If you want
            tips, need help debugging your bake, or are in the Redmond, WA
            area and would like a starter, feel free to{" "}
            <a href={`mailto:${siteConfig.email}`} className="text-primary hover:underline">reach out</a> 😊
          </p>
        </RevealOnScroll>

        <RevealOnScroll className="mt-8 lg:col-start-2 lg:row-start-1 lg:mt-0" delay={200}>
          <SkillsRadarChart />
        </RevealOnScroll>
      </div>

      <div className="flex flex-col gap-12 lg:flex-row">
        <div className="lg:w-7/12">
          <Timeline title="Career" items={careers} />
        </div>

        <div className="space-y-12 lg:w-5/12">
          <Timeline title="Education" items={education} />
          <Timeline title="Teaching Experience" items={teachingExp} />
        </div>
      </div>
    </div>
  );
}
