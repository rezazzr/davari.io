import { qas } from "@/data/qas";
import RevealOnScroll from "@/components/RevealOnScroll";
import PageHeader from "@/components/PageHeader";
import SurfaceCard from "@/components/SurfaceCard";
import { createPageMetadata } from "@/lib/metadata";

export const metadata = createPageMetadata({
  title: "FAQ",
  description: "Frequently asked questions.",
  path: "/faq",
});

export default function FaqPage() {
  return (
    <div>
      <PageHeader title="FAQ" />

      <div className="mt-8 space-y-8">
        {qas.map((qa, index) => (
          <RevealOnScroll key={qa.question} index={index}>
            <SurfaceCard interactive={false} className="p-6">
              <h3 className="font-semibold">{qa.question}</h3>
              <p
                className="mt-2 text-sm leading-relaxed text-text-muted [&_a]:text-primary [&_a]:underline"
                dangerouslySetInnerHTML={{ __html: qa.answer }}
              />
            </SurfaceCard>
          </RevealOnScroll>
        ))}
      </div>
    </div>
  );
}
