import { publications } from "@/data/publications";
import PublicationSearch from "@/components/PublicationSearch";
import PageHeader from "@/components/PageHeader";
import { createPageMetadata } from "@/lib/metadata";

export const metadata = createPageMetadata({
  title: "Publication",
  ogTitle: "Publications",
  description: "Reza's publications.",
  path: "/publication",
});

export default function PublicationPage() {
  return (
    <div>
      <PageHeader title="Refereed Conference Proceedings">
        Publications by year.{" "}
        <span className="text-heading">*</span> indicates that authors
        contributed equally.
      </PageHeader>

      <PublicationSearch publications={publications} />
    </div>
  );
}
