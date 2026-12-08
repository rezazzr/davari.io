import fs from "node:fs";
import path from "node:path";
import matter from "gray-matter";

export interface MarkdownDocument {
  slug: string;
  data: Record<string, unknown>;
  content: string;
}

export class MarkdownRepository {
  readonly directory: string;

  constructor(
    relativeDirectory: string,
    private readonly extensions = [".md"]
  ) {
    this.directory = path.join(
      process.cwd(),
      "src/content",
      relativeDirectory
    );
  }

  listSlugs() {
    return fs
      .readdirSync(this.directory)
      .filter((file) => this.extensions.some((extension) => file.endsWith(extension)))
      .map((file) => file.slice(0, file.lastIndexOf(".")))
      .sort();
  }

  read(slug: string): MarkdownDocument {
    if (path.basename(slug) !== slug) {
      throw new Error(`Invalid Markdown slug: ${slug}`);
    }

    for (const extension of this.extensions) {
      const file = path.join(this.directory, `${slug}${extension}`);
      if (!fs.existsSync(file)) continue;

      const parsed = matter(fs.readFileSync(file, "utf8"));
      return { slug, data: parsed.data, content: parsed.content };
    }

    throw new Error(`Markdown document "${slug}" was not found in ${this.directory}`);
  }
}
