interface StatusBadgeProps {
  label: string;
  tone?: "neutral" | "success" | "warning" | "danger";
}

const TONE_CLASSES: Record<NonNullable<StatusBadgeProps["tone"]>, string> = {
  neutral: "bg-zinc-100 text-zinc-700 border-zinc-300",
  success: "bg-emerald-50 text-emerald-800 border-emerald-300",
  warning: "bg-amber-50 text-amber-800 border-amber-300",
  danger: "bg-rose-50 text-rose-800 border-rose-300",
};

export function StatusBadge({ label, tone = "neutral" }: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium tracking-tight ${TONE_CLASSES[tone]}`}
    >
      {label}
    </span>
  );
}

export function statusTone(status: string): NonNullable<StatusBadgeProps["tone"]> {
  if (status === "answered" || status === "passed" || status === "improved") return "success";
  if (status === "insufficient_context") return "warning";
  if (status === "verification_failed" || status === "failed" || status === "regressed") {
    return "danger";
  }
  return "neutral";
}
