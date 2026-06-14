"use client";

import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, Dispatch, DragEvent, SetStateAction } from "react";
import Image from "next/image";
import clsx from "clsx";
import { File, FileAudio, FileZip, ICON, Image as ImageIcon, Paperclip, X } from "@/components/ui/icon";
import { ByteAPI } from "@/lib/api";
import { asText } from "@/lib/format";
import type { AttachmentRecord, ImageOcr, ImagePreflight, VideoChapter, VideoKeyframe, VoiceTranscriptSummary } from "@/lib/types";
import { InlineError } from "@/components/ui/primitives";

function kindIcon(fileKind: string) {
  if (fileKind === "image") return ImageIcon;
  if (fileKind === "archive") return FileZip;
  if (fileKind === "audio" || fileKind === "video") return FileAudio;
  return File;
}

function readableSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTimestamp(ms: number): string {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes.toString().padStart(2, "0")}:${seconds.toString().padStart(2, "0")}`;
}

interface UploadingItem {
  key: string;
  name: string;
}

export function AttachmentBar({
  attachments,
  setAttachments,
  disabled,
  onPendingChange,
}: {
  attachments: AttachmentRecord[];
  setAttachments: Dispatch<SetStateAction<AttachmentRecord[]>>;
  disabled?: boolean;
  // Fires whenever the bar has work in flight (either an HTTP upload or a
  // background extraction). Parents use this to gate their Send button so a
  // prompt can't be submitted while the attachment is still incomplete.
  onPendingChange?: (pending: boolean) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState<UploadingItem[]>([]);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [previews, setPreviews] = useState<Record<string, string>>({});
  // Mirror of previews so the unmount cleanup can revoke without re-running on every change.
  const previewsRef = useRef(previews);
  previewsRef.current = previews;
  const [expandedTranscriptId, setExpandedTranscriptId] = useState<string | null>(null);
  const [transcripts, setTranscripts] = useState<Record<string, VoiceTranscriptSummary | { error: string }>>({});
  const [expandedVideoId, setExpandedVideoId] = useState<string | null>(null);
  const [videoData, setVideoData] = useState<Record<string, { chapters: VideoChapter[]; keyframes: VideoKeyframe[] } | { error: string }>>({});
  const [expandedImageId, setExpandedImageId] = useState<string | null>(null);
  const [imageData, setImageData] = useState<Record<string, { preflight: ImagePreflight; ocr: ImageOcr } | { error: string }>>({});

  const pending = uploading.length > 0 || attachments.some((item) => item.status === "extracting");
  useEffect(() => {
    onPendingChange?.(pending);
  }, [pending, onPendingChange]);

  // Audio and video transcribe in the background -- poll until they are ready.
  // Keyed on the pending-id set (not the whole array) so the interval survives the
  // setAttachments updates the poll itself fires; in-flight ids are tracked so we never
  // stack a second GET on an id whose previous poll hasn't returned.
  const pendingKey = attachments
    .filter((item) => item.status === "extracting")
    .map((item) => item.id)
    .sort()
    .join(",");
  useEffect(() => {
    if (!pendingKey) return;
    const ids = pendingKey.split(",");
    const inFlight = new Set<string>();
    const timer = setInterval(() => {
      for (const id of ids) {
        if (inFlight.has(id)) continue;
        inFlight.add(id);
        ByteAPI.attachments
          .get(id)
          .then((updated) => {
            setAttachments((prev) => {
              const current = prev.find((item) => item.id === updated.id);
              if (!current || current.status === updated.status) return prev;
              return prev.map((item) => (item.id === updated.id ? updated : item));
            });
          })
          .catch(() => undefined)
          .finally(() => inFlight.delete(id));
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [pendingKey, setAttachments]);

  // Revoke any outstanding preview object URLs on unmount (navigating away mid-upload).
  useEffect(() => {
    return () => {
      for (const url of Object.values(previewsRef.current)) URL.revokeObjectURL(url);
    };
  }, []);

  const uploadFiles = async (files: File[]) => {
    if (!files.length) return;
    setError(null);
    for (const file of files) {
      const key = crypto.randomUUID();
      setUploading((items) => [...items, { key, name: file.name }]);
      try {
        const record = await ByteAPI.attachments.upload(file);
        if (file.type.startsWith("image/")) {
          // Only mint the object URL if we'll keep it -- a deduped re-upload must not leak one.
          setPreviews((prev) => (prev[record.id] ? prev : { ...prev, [record.id]: URL.createObjectURL(file) }));
        }
        setAttachments((prev) => (prev.some((item) => item.id === record.id) ? prev : [...prev, record]));
      } catch (err) {
        setError(asText(err));
      } finally {
        setUploading((items) => items.filter((item) => item.key !== key));
      }
    }
  };

  const onPick = (event: ChangeEvent<HTMLInputElement>) => {
    void uploadFiles(Array.from(event.target.files ?? []));
    event.target.value = "";
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    if (disabled) return;
    void uploadFiles(Array.from(event.dataTransfer.files ?? []));
  };

  const remove = (id: string) => {
    const url = previews[id];
    if (url) URL.revokeObjectURL(url);
    const dropKey = <T,>(prev: Record<string, T>) => {
      if (!prev[id]) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    };
    setPreviews(dropKey);
    setAttachments((prev) => prev.filter((item) => item.id !== id));
    setTranscripts(dropKey);
    setVideoData(dropKey);
    setImageData(dropKey);
    if (expandedTranscriptId === id) setExpandedTranscriptId(null);
    if (expandedVideoId === id) setExpandedVideoId(null);
    if (expandedImageId === id) setExpandedImageId(null);
  };

  const toggleTranscript = async (attachmentId: string) => {
    if (expandedTranscriptId === attachmentId) {
      setExpandedTranscriptId(null);
      return;
    }
    setExpandedTranscriptId(attachmentId);
    if (transcripts[attachmentId]) return;
    try {
      const result = await ByteAPI.voice.transcript(attachmentId);
      setTranscripts((prev) => ({ ...prev, [attachmentId]: result as unknown as VoiceTranscriptSummary }));
    } catch (err) {
      setTranscripts((prev) => ({ ...prev, [attachmentId]: { error: asText(err) } }));
    }
  };

  const toggleVideoDrawer = async (attachmentId: string) => {
    if (expandedVideoId === attachmentId) {
      setExpandedVideoId(null);
      return;
    }
    setExpandedVideoId(attachmentId);
    if (videoData[attachmentId]) return;
    try {
      const [chaptersResult, keyframesResult] = await Promise.all([
        ByteAPI.video.chapters(attachmentId),
        ByteAPI.video.keyframes(attachmentId, { limit: 12 }),
      ]);
      const chapters = ((chaptersResult as { chapters?: VideoChapter[] }).chapters ?? []) as VideoChapter[];
      const keyframes = ((keyframesResult as { keyframes?: VideoKeyframe[] }).keyframes ?? []) as VideoKeyframe[];
      setVideoData((prev) => ({ ...prev, [attachmentId]: { chapters, keyframes } }));
    } catch (err) {
      setVideoData((prev) => ({ ...prev, [attachmentId]: { error: asText(err) } }));
    }
  };

  const toggleImageDrawer = async (attachmentId: string) => {
    if (expandedImageId === attachmentId) {
      setExpandedImageId(null);
      return;
    }
    setExpandedImageId(attachmentId);
    if (imageData[attachmentId]) return;
    try {
      const [preflightResult, ocrResult] = await Promise.all([
        ByteAPI.image.preflight(attachmentId),
        ByteAPI.image.ocr(attachmentId),
      ]);
      setImageData((prev) => ({
        ...prev,
        [attachmentId]: {
          preflight: preflightResult as unknown as ImagePreflight,
          ocr: ocrResult as unknown as ImageOcr,
        },
      }));
    } catch (err) {
      setImageData((prev) => ({ ...prev, [attachmentId]: { error: asText(err) } }));
    }
  };

  const hasItems = attachments.length > 0 || uploading.length > 0;

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      className={clsx(
        "grid gap-2 rounded-[var(--radius-control)] border px-3 py-2 transition-colors duration-150",
        dragging ? "border-accent bg-accent-soft" : "border-line bg-background/40",
      )}
    >
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={disabled}
          className="focus-ring inline-flex items-center gap-1.5 rounded-[var(--radius-control)] border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-muted transition-colors duration-150 hover:border-accent/50 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-[var(--disabled-opacity)]"
        >
          <Paperclip size={ICON.sm} />
          Attach files
        </button>
        {!hasItems ? (
          <span className="text-xs text-subtle">Drop any file — Byte distills it to what your question needs.</span>
        ) : null}
        {attachments.map((item) => {
          const Icon = kindIcon(item.file_kind);
          const pending = item.status === "extracting";
          const failed = item.status !== "ready" && !pending;
          const preview = previews[item.id];
          const isMedia = item.file_kind === "audio" || item.file_kind === "video";
          const transcriptOpen = expandedTranscriptId === item.id;
          return (
            <span
              key={item.id}
              className={clsx(
                "inline-flex max-w-full items-center gap-1.5 rounded-[var(--radius-control)] border py-1 pl-1.5 pr-2 text-xs",
                failed ? "border-caution/40 bg-caution/10 text-caution" : "border-line bg-panel",
                pending ? "text-muted" : failed ? "" : "text-foreground",
              )}
            >
              {pending ? (
                <span className="h-2.5 w-2.5 shrink-0 rounded-full breathe bg-accent" />
              ) : preview ? (
                <Image src={preview} alt="" width={20} height={20} unoptimized className="h-5 w-5 shrink-0 rounded-sm object-cover" />
              ) : (
                <Icon size={ICON.sm} className="shrink-0" />
              )}
              <span className="truncate">{item.filename}</span>
              <span className="shrink-0 text-subtle">
                {pending ? "transcribing…" : failed ? item.status : readableSize(item.size_bytes)}
              </span>
              {isMedia && !pending && !failed ? (
                <button
                  type="button"
                  onClick={() => void toggleTranscript(item.id)}
                  className="focus-ring shrink-0 rounded border border-line/60 px-1.5 py-0.5 text-[10px] text-muted hover:text-foreground"
                  aria-expanded={transcriptOpen}
                >
                  {transcriptOpen ? "hide transcript" : "transcript"}
                </button>
              ) : null}
              {item.file_kind === "video" && !pending && !failed ? (
                <button
                  type="button"
                  onClick={() => void toggleVideoDrawer(item.id)}
                  className="focus-ring shrink-0 rounded border border-line/60 px-1.5 py-0.5 text-[10px] text-muted hover:text-foreground"
                  aria-expanded={expandedVideoId === item.id}
                >
                  {expandedVideoId === item.id ? "hide frames" : "scenes"}
                </button>
              ) : null}
              {item.file_kind === "image" && !pending && !failed ? (
                <button
                  type="button"
                  onClick={() => void toggleImageDrawer(item.id)}
                  className="focus-ring shrink-0 rounded border border-line/60 px-1.5 py-0.5 text-[10px] text-muted hover:text-foreground"
                  aria-expanded={expandedImageId === item.id}
                >
                  {expandedImageId === item.id ? "hide details" : "details"}
                </button>
              ) : null}
              <button
                type="button"
                onClick={() => remove(item.id)}
                aria-label={`Remove ${item.filename}`}
                className="focus-ring shrink-0 text-muted hover:text-foreground"
              >
                <X size={ICON.sm} weight="bold" />
              </button>
            </span>
          );
        })}
        {uploading.map((item) => (
          <span
            key={item.key}
            className="inline-flex max-w-full items-center gap-1.5 rounded-[var(--radius-control)] border border-line bg-panel px-2 py-1 text-xs text-muted"
          >
            <span className="h-2 w-2 shrink-0 rounded-full breathe bg-accent" />
            <span className="truncate">{item.name}</span>
          </span>
        ))}
      </div>
      {expandedTranscriptId && transcripts[expandedTranscriptId] ? (
        <VoiceTranscriptDrawer record={transcripts[expandedTranscriptId]!} />
      ) : null}
      {expandedVideoId && videoData[expandedVideoId] ? (
        <VideoSceneDrawer record={videoData[expandedVideoId]!} />
      ) : null}
      {expandedImageId && imageData[expandedImageId] ? (
        <ImageDetailsDrawer record={imageData[expandedImageId]!} />
      ) : null}
      <InlineError message={error} />
      <input ref={inputRef} type="file" multiple onChange={onPick} className="hidden" />
    </div>
  );
}

function VideoSceneDrawer({ record }: { record: { chapters: VideoChapter[]; keyframes: VideoKeyframe[] } | { error: string } }) {
  if ("error" in record) {
    return (
      <div className="rounded-[var(--radius-control)] border border-caution/40 bg-caution/10 px-3 py-2 text-xs text-caution">
        Scene data unavailable: {record.error}
      </div>
    );
  }
  const { chapters, keyframes } = record;
  if (chapters.length === 0 && keyframes.length === 0) {
    return (
      <div className="rounded-[var(--radius-control)] border border-line bg-background/60 px-3 py-2 text-xs text-muted">
        Scene index is still building. Refresh in a moment.
      </div>
    );
  }
  return (
    <div className="grid gap-2 rounded-[var(--radius-control)] border border-line bg-background/60 px-3 py-2">
      {chapters.length > 0 ? (
        <ul className="grid gap-1 text-[11px]">
          {chapters.map((chapter) => (
            <li key={chapter.id} className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-foreground">{formatTimestamp(chapter.start_ms)}</span>
              <span className="text-muted">{chapter.title}</span>
              {chapter.summary ? <span className="text-subtle">— {chapter.summary}</span> : null}
            </li>
          ))}
        </ul>
      ) : null}
      {keyframes.length > 0 ? (
        <div className="flex flex-wrap gap-1.5">
          {keyframes.map((frame) => (
            <a
              key={frame.id}
              href={frame.bytes_uri || "#"}
              target={frame.bytes_uri?.startsWith("http") ? "_blank" : undefined}
              rel="noopener noreferrer"
              className="inline-flex shrink-0 items-center gap-1 rounded border border-line/60 bg-panel px-1.5 py-0.5 text-[10px] text-muted hover:text-foreground"
              title={frame.ocr_text || `frame @ ${formatTimestamp(frame.timestamp_ms)}`}
            >
              <span className="font-mono">{formatTimestamp(frame.timestamp_ms)}</span>
              {frame.ocr_text ? <span className="max-w-[8rem] truncate">{frame.ocr_text}</span> : null}
            </a>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function ImageDetailsDrawer({ record }: { record: { preflight: ImagePreflight; ocr: ImageOcr } | { error: string } }) {
  if ("error" in record) {
    return (
      <div className="rounded-[var(--radius-control)] border border-caution/40 bg-caution/10 px-3 py-2 text-xs text-caution">
        Image details unavailable: {record.error}
      </div>
    );
  }
  const { preflight, ocr } = record;
  const compressionPct = preflight.size_bytes_original > 0
    ? Math.round(100 - (preflight.size_bytes_normalized / preflight.size_bytes_original) * 100)
    : 0;
  return (
    <div className="grid gap-2 rounded-[var(--radius-control)] border border-line bg-background/60 px-3 py-2">
      <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted">
        <span>
          <span className="text-subtle">class</span>{" "}
          <span className="font-mono text-foreground">{preflight.classification || "—"}</span>
          {preflight.classification_confidence > 0 ? (
            <span className="text-subtle"> · {(preflight.classification_confidence * 100).toFixed(0)}%</span>
          ) : null}
        </span>
        <span>
          <span className="text-subtle">dims</span>{" "}
          <span className="font-mono text-foreground">{preflight.width}x{preflight.height}</span>
        </span>
        <span>
          <span className="text-subtle">aspect</span> {preflight.aspect_ratio.toFixed(2)}
        </span>
        <span>
          <span className="text-subtle">size</span> {readableSize(preflight.size_bytes_normalized)}
          {compressionPct > 0 ? <span className="text-subtle"> · -{compressionPct}%</span> : null}
        </span>
        <span>
          <span className="text-subtle">edges</span> {preflight.edge_density.toFixed(3)}
        </span>
        <span>
          <span className="text-subtle">entropy</span> {preflight.color_entropy.toFixed(2)}
        </span>
      </div>
      {ocr.character_count > 0 ? (
        <div className="grid gap-1 text-[11px]">
          <div className="flex flex-wrap items-center gap-3 text-muted">
            <span>
              <span className="text-subtle">ocr chars</span> {ocr.character_count}
            </span>
            <span>
              <span className="text-subtle">ocr lines</span> {ocr.lines}
            </span>
            <span>
              <span className="text-subtle">density</span> {ocr.density.toFixed(2)}/10k px
            </span>
          </div>
          <p className="max-h-24 overflow-y-auto whitespace-pre-wrap text-xs leading-relaxed text-foreground">
            {ocr.text}
          </p>
        </div>
      ) : (
        <span className="text-[11px] text-subtle">No text detected.</span>
      )}
    </div>
  );
}

function VoiceTranscriptDrawer({ record }: { record: VoiceTranscriptSummary | { error: string } }) {
  if ("error" in record) {
    return (
      <div className="rounded-[var(--radius-control)] border border-caution/40 bg-caution/10 px-3 py-2 text-xs text-caution">
        Transcript unavailable: {record.error}
      </div>
    );
  }
  const summary = record;
  return (
    <div className="grid gap-2 rounded-[var(--radius-control)] border border-line bg-background/60 px-3 py-2">
      <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted">
        <span>
          <span className="text-subtle">tier</span> <span className="font-mono text-foreground">{summary.model_tier}</span>
        </span>
        <span>
          <span className="text-subtle">model</span> <span className="font-mono text-foreground">{summary.model_ref || "—"}</span>
        </span>
        <span>
          <span className="text-subtle">language</span> {summary.language || "—"}
        </span>
        <span>
          <span className="text-subtle">spoken</span> {formatTimestamp(summary.spoken_ms)} / {formatTimestamp(summary.duration_ms)}
        </span>
        <span>
          <span className="text-subtle">conf</span> {(summary.confidence_mean * 100).toFixed(0)}%
        </span>
        <span>
          <span className="text-subtle">segments</span> {summary.segment_count}
        </span>
      </div>
      <p className="max-h-40 overflow-y-auto whitespace-pre-wrap text-xs leading-relaxed text-foreground">
        {summary.text || "(no transcript text)"}
      </p>
    </div>
  );
}
