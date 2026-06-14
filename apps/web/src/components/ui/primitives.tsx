// Barrel: the UI primitives live in per-family modules (split from the old monolith).
export { Button, IconButton, CopyButton, BUTTON_ICON, buttonClassName } from "./button";
export { Field, TextareaField, SelectField, Switch } from "./field";
export { StatusPill, InlineError, SuccessNote, type StatusValue } from "./status";
export { Panel, Metric, EmptyState, CommandPanel } from "./panel";
export { DataTable, TraceTable, SignalRow, type TraceColumn } from "./table";
export { CommandBar, EvidenceRail, WorkbenchShell, ReadinessStepper } from "./layout";
export { RichText } from "./rich-text";
export { useConfirm, type ConfirmOptions } from "./confirm";
