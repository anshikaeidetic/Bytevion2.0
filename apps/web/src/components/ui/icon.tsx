"use client";

import { forwardRef } from "react";
import type { ComponentPropsWithoutRef, ForwardRefExoticComponent, RefAttributes } from "react";
import {
  ArrowLeft as LuArrowLeft,
  ArrowRight as LuArrowRight,
  AudioLines as LuAudioLines,
  Cable as LuCable,
  ChevronDown as LuChevronDown,
  ChevronRight as LuChevronRight,
  CircleAlert as LuCircleAlert,
  CircleCheck as LuCircleCheck,
  CircuitBoard as LuCircuitBoard,
  Coins as LuCoins,
  Compass as LuCompass,
  Copy as LuCopy,
  Cpu as LuCpu,
  Database as LuDatabase,
  Eye as LuEye,
  EyeOff as LuEyeOff,
  File as LuFile,
  FileArchive as LuFileArchive,
  FileMusic as LuFileMusic,
  FileText as LuFileText,
  Gauge as LuGauge,
  GitBranch as LuGitBranch,
  Image as LuImage,
  Info as LuInfo,
  Key as LuKey,
  LayoutGrid as LuLayoutGrid,
  type LucideIcon,
  MessageSquareText as LuMessageSquareText,
  Monitor as LuMonitor,
  Moon as LuMoon,
  Paperclip as LuPaperclip,
  Receipt as LuReceipt,
  RefreshCw as LuRefreshCw,
  Scissors as LuScissors,
  Search as LuSearch,
  Send as LuSend,
  Settings as LuSettings,
  ShieldCheck as LuShieldCheck,
  SlidersHorizontal as LuSlidersHorizontal,
  Sun as LuSun,
  Terminal as LuTerminal,
  Trash2 as LuTrash2,
  TrendingDown as LuTrendingDown,
  X as LuX,
  Zap as LuZap,
} from "lucide-react";

// Lucide adapter under the names the app already imports from @phosphor-icons/react.
// Keeps every <Icon size={n} weight="bold" /> call site working: Phosphor `weight`
// maps to Lucide strokeWidth, Phosphor-only props are dropped, the rest pass through.

// One icon-size scale for the whole app. Call sites pick a semantic step instead of a raw px
// literal, so the icon set never drifts across 11/13/15/19 again. xs=inline-with-text,
// sm=dense controls/chips, md=buttons/section actions, lg=toggles, nav=rail.
export const ICON = { xs: 12, sm: 14, md: 16, lg: 18, nav: 20 } as const;

export type IconWeight = "thin" | "light" | "regular" | "bold" | "fill" | "duotone";

export interface IconProps extends ComponentPropsWithoutRef<"svg">, RefAttributes<SVGSVGElement> {
  alt?: string;
  color?: string;
  size?: string | number;
  weight?: IconWeight;
  mirrored?: boolean;
}

export type Icon = ForwardRefExoticComponent<IconProps>;

// Phosphor draws weight as fill/stroke density; Lucide is stroke-only. Each weight maps to a
// base stroke at the 16px reference box; fill/duotone read as the heaviest stroke (no true
// fill in this set, so they get presence via weight rather than a silent downgrade to regular).
const STROKE_AT_16: Record<IconWeight, number> = {
  thin: 1.25,
  light: 1.5,
  regular: 1.75,
  bold: 2.25,
  fill: 2.5,
  duotone: 2.25,
};

// Constant optical density across sizes: the stroke is scaled so a glyph in a 13px box is not
// ~2x heavier than the same glyph in a 19px box (the wireframe tell). Reference box = 16px.
function strokeFor(weight: IconWeight, size: string | number): number {
  const px = typeof size === "number" ? size : 16;
  const scaled = (STROKE_AT_16[weight] * 16) / px;
  return Math.max(1, Math.min(2.75, scaled));
}

// Phosphor regular default size is 1em; Lucide defaults to 24. Match Phosphor's 1em so
// unsized icons inherit the font box rather than jumping to 24px.
function adapt(LucideComponent: LucideIcon, name: string): Icon {
  const Wrapped = forwardRef<SVGSVGElement, IconProps>(function IconAdapter(
    { weight = "regular", size = "1em", mirrored, alt, strokeWidth, style, ...rest },
    ref,
  ) {
    return (
      <LucideComponent
        ref={ref}
        size={size}
        strokeWidth={strokeWidth ?? strokeFor(weight, size)}
        aria-label={alt}
        style={mirrored ? { transform: "scaleX(-1)", ...style } : style}
        {...rest}
      />
    );
  });
  Wrapped.displayName = name;
  return Wrapped as unknown as Icon;
}

// Phosphor name -> closest Lucide glyph.
export const ArrowRight: Icon = adapt(LuArrowRight, "ArrowRight");
export const ArrowLeft: Icon = adapt(LuArrowLeft, "ArrowLeft");
export const CaretRight: Icon = adapt(LuChevronRight, "CaretRight");
export const CaretDown: Icon = adapt(LuChevronDown, "CaretDown");
export const ArrowsClockwise: Icon = adapt(LuRefreshCw, "ArrowsClockwise");
export const ChatCircleText: Icon = adapt(LuMessageSquareText, "ChatCircleText");
export const CheckCircle: Icon = adapt(LuCircleCheck, "CheckCircle");
export const Circuitry: Icon = adapt(LuCircuitBoard, "Circuitry");
export const Coins: Icon = adapt(LuCoins, "Coins");
export const Compass: Icon = adapt(LuCompass, "Compass");
export const Copy: Icon = adapt(LuCopy, "Copy");
export const Cpu: Icon = adapt(LuCpu, "Cpu");
export const Database: Icon = adapt(LuDatabase, "Database");
export const Desktop: Icon = adapt(LuMonitor, "Desktop");
export const Eye: Icon = adapt(LuEye, "Eye");
export const EyeSlash: Icon = adapt(LuEyeOff, "EyeSlash");
export const Faders: Icon = adapt(LuSlidersHorizontal, "Faders");
export const File: Icon = adapt(LuFile, "File");
export const FileAudio: Icon = adapt(LuFileMusic, "FileAudio");
export const FileText: Icon = adapt(LuFileText, "FileText");
export const FileZip: Icon = adapt(LuFileArchive, "FileZip");
export const Gauge: Icon = adapt(LuGauge, "Gauge");
export const GearSix: Icon = adapt(LuSettings, "GearSix");
export const GitBranch: Icon = adapt(LuGitBranch, "GitBranch");
export const Image: Icon = adapt(LuImage, "Image");
export const Info: Icon = adapt(LuInfo, "Info");
export const Key: Icon = adapt(LuKey, "Key");
export const Lightning: Icon = adapt(LuZap, "Lightning");
export const ListMagnifyingGlass: Icon = adapt(LuSearch, "ListMagnifyingGlass");
export const MagnifyingGlass: Icon = adapt(LuSearch, "MagnifyingGlass");
export const Moon: Icon = adapt(LuMoon, "Moon");
export const PaperPlaneTilt: Icon = adapt(LuSend, "PaperPlaneTilt");
export const Paperclip: Icon = adapt(LuPaperclip, "Paperclip");
export const PlugsConnected: Icon = adapt(LuCable, "PlugsConnected");
export const Receipt: Icon = adapt(LuReceipt, "Receipt");
export const Scissors: Icon = adapt(LuScissors, "Scissors");
export const ShieldCheck: Icon = adapt(LuShieldCheck, "ShieldCheck");
export const SquaresFour: Icon = adapt(LuLayoutGrid, "SquaresFour");
export const Sun: Icon = adapt(LuSun, "Sun");
export const Terminal: Icon = adapt(LuTerminal, "Terminal");
export const Trash: Icon = adapt(LuTrash2, "Trash");
export const TrendDown: Icon = adapt(LuTrendingDown, "TrendDown");
export const WarningCircle: Icon = adapt(LuCircleAlert, "WarningCircle");
export const Waveform: Icon = adapt(LuAudioLines, "Waveform");
export const X: Icon = adapt(LuX, "X");
