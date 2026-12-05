import type { ReactNode } from "react";

export type Tone = "green" | "amber" | "red" | "blue" | "grey";

export function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}
