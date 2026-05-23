"use client";

import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, Dispatch, DragEvent, SetStateAction } from "react";
import Image from "next/image";
import clsx from "clsx";
import { File, FileZip, Image as ImageIcon, Paperclip, X } from "@phosphor-icons/react";
import { ByteAPI } from "@/lib/api";
import { asText } from "@/lib/format";
import type { AttachmentRecord } from "@/lib/types";
import { InlineError } from "@/components/ui/primitives";

function kindIcon(fileKind: string) {
  if (fileKind === "image") return ImageIcon;
  if (fileKind === "archive") return FileZip;
  return File;
}

function readableSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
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

  const pending = uploading.length > 0 || attachments.some((item) => item.status === "extracting");
  useEffect(() => {
    onPendingChange?.(pending);
  }, [pending, onPendingChange]);

  // Audio and video transcribe in the background -- poll until they are ready.
  useEffect(() => {
    const pendingIds = attachments.filter((item) => item.status === "extracting").map((item) => item.id);
    if (pendingIds.length === 0) return;
    const timer = setInterval(() => {
      for (const id of pendingIds) {
        ByteAPI.attachments
          .get(id)
          .then((updated) => {
            setAttachments((prev) => {
              const current = prev.find((item) => item.id === updated.id);
              if (!current || current.status === updated.status) return prev;
              return prev.map((item) => (item.id === updated.id ? updated : item));
            });
          })
          .catch(() => undefined);
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [attachments, setAttachments]);

  const uploadFiles = async (files: File[]) => {
    if (!files.length) return;
    setError(null);
    for (const file of files) {
      const key = crypto.randomUUID();
      setUploading((items) => [...items, { key, name: file.name }]);
      try {
        const record = await ByteAPI.attachments.upload(file);
        if (file.type.startsWith("image/")) {
          const url = URL.createObjectURL(file);
          setPreviews((prev) => (prev[record.id] ? prev : { ...prev, [record.id]: url }));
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
    setPreviews((prev) => {
      if (!prev[id]) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
    setAttachments((prev) => prev.filter((item) => item.id !== id));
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
        "grid gap-2 rounded-md border border-dashed px-3 py-2 transition duration-200",
        dragging ? "border-accent bg-accent-soft" : "border-line bg-background/40",
      )}
    >
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={disabled}
          className="focus-ring inline-flex items-center gap-1.5 rounded-md border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-muted transition duration-200 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Paperclip size={15} />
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
          return (
            <span
              key={item.id}
              className={clsx(
                "inline-flex max-w-full items-center gap-1.5 rounded-md border py-1 pl-1.5 pr-2 text-xs",
                failed ? "border-caution/40 bg-caution/10 text-caution" : "border-line bg-panel",
                pending ? "text-muted" : failed ? "" : "text-foreground",
              )}
            >
              {pending ? (
                <span className="h-2.5 w-2.5 shrink-0 rounded-full breathe bg-accent" />
              ) : preview ? (
                <Image src={preview} alt="" width={20} height={20} unoptimized className="h-5 w-5 shrink-0 rounded-sm object-cover" />
              ) : (
                <Icon size={14} className="shrink-0" />
              )}
              <span className="truncate">{item.filename}</span>
              <span className="shrink-0 text-subtle">
                {pending ? "transcribing…" : failed ? item.status : readableSize(item.size_bytes)}
              </span>
              <button
                type="button"
                onClick={() => remove(item.id)}
                aria-label={`Remove ${item.filename}`}
                className="focus-ring shrink-0 text-muted hover:text-foreground"
              >
                <X size={13} weight="bold" />
              </button>
            </span>
          );
        })}
        {uploading.map((item) => (
          <span
            key={item.key}
            className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-line bg-panel px-2 py-1 text-xs text-muted"
          >
            <span className="h-2 w-2 shrink-0 rounded-full breathe bg-accent" />
            <span className="truncate">{item.name}</span>
          </span>
        ))}
      </div>
      <InlineError message={error} />
      <input ref={inputRef} type="file" multiple onChange={onPick} className="hidden" />
    </div>
  );
}
