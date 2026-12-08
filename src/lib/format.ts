const longDate = new Intl.DateTimeFormat("en-US", {
  year: "numeric",
  month: "long",
  day: "numeric",
});

export function formatLongDate(value: string | Date) {
  return longDate.format(new Date(value));
}
