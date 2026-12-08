export interface BibtexEntry {
  type: string;
  key: string;
  fields: Array<[string, string]>;
}

export function parseBibtex(citation: string): BibtexEntry | null {
  const header = citation.match(/@(\w+)\{\s*([^,\s]+)\s*,/);
  if (!header) return null;

  const [, type, key] = header;
  const body = citation.slice((header.index ?? 0) + header[0].length);
  const fields: BibtexEntry["fields"] = [];
  const fieldPattern = /(\w+)\s*=\s*/g;
  let match: RegExpExecArray | null;

  while ((match = fieldPattern.exec(body))) {
    const field = match[1];
    let cursor = fieldPattern.lastIndex;

    while (/\s/.test(body[cursor] ?? "") && cursor < body.length) cursor++;

    let value = "";
    if (body[cursor] === "{" || body[cursor] === '"') {
      const opening = body[cursor];
      const closing = opening === "{" ? "}" : '"';
      let depth = opening === "{" ? 1 : 0;
      let end = cursor + 1;

      for (; end < body.length; end++) {
        if (opening === "{") {
          if (body[end] === "{") depth++;
          if (body[end] === "}") depth--;
          if (depth === 0) break;
        } else if (body[end] === closing) {
          break;
        }
      }

      value = body.slice(cursor + 1, end);
      cursor = end + 1;
    } else {
      const bare = body.slice(cursor).match(/^[^,\s}]+/);
      value = bare?.[0] ?? "";
      cursor += value.length;
    }

    fields.push([field, value.trim()]);
    fieldPattern.lastIndex = cursor;
  }

  return { type, key, fields };
}

export function citationYear(citation: string) {
  const year = parseBibtex(citation)?.fields.find(([key]) => key === "year")?.[1];
  return year ? Number.parseInt(year, 10) : 0;
}
