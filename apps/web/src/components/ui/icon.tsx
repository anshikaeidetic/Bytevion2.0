"use client";

import { forwardRef } from "react";
import type { ComponentPropsWithoutRef, ForwardRefExoticComponent, RefAttributes } from "react";
import {
  ArrowLeft as LuArrowLeft,
  ArrowRight as LuArrowRight,
  AudioLines as LuAudioLines,
  Cable as LuCable,
  ChevronRight as LuChevronRight,
  CircleAlert as LuCircleAlert,
  CircleCheck as LuCircleCheck,
  ChartNoAxesCombined as LuChartNoAxesCombined,
  CircuitBoard as LuCircuitBoard,
  Coins as LuCoins,
  Compass as LuCompass,
  Copy as LuCopy,
  Cpu as LuCpu,
  Database as LuDatabase,
  Download as LuDownload,
  Eye as LuEye,
  EyeOff as LuEyeOff,
  File as LuFile,
  FileArchive as LuFileArchive,
  FileMusic as LuFileMusic,
  FileText as LuFileText,
  Gauge as LuGauge,
  Landmark as LuLandmark,
  GitBranch as LuGitBranch,
  Image as LuImage,
  Info as LuInfo,
  Key as LuKey,
  LayoutGrid as LuLayoutGrid,
  Link as LuLink,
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
  Users as LuUsers,
  WalletCards as LuWalletCards,
  Wrench as LuWrench,
  X as LuX,
  Zap as LuZap,
} from "lucide-react";

// Lucide adapter under the names the app already imports from @phosphor-icons/react.
// Keeps every <Icon size={n} weight="bold" /> call site working: Phosphor `weight`
// maps to Lucide strokeWidth, Phosphor-only props are dropped, the rest pass through.

export type IconWeight = "thin" | "light" | "regular" | "bold" | "fill" | "duotone";

export interface IconProps extends ComponentPropsWithoutRef<"svg">, RefAttributes<SVGSVGElement> {
  alt?: string;
  color?: string;
  size?: string | number;
  weight?: IconWeight;
  mirrored?: boolean;
}

export type Icon = ForwardRefExoticComponent<IconProps>;

// Phosphor draws weight as fill/stroke density; Lucide is stroke-only. Map to a stroke
// width that reads at the same visual presence (no fill, so fill/duotone stay at 2).
const STROKE: Record<IconWeight, number> = {
  thin: 1.25,
  light: 1.5,
  regular: 2,
  bold: 2.25,
  fill: 2,
  duotone: 2,
};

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
        strokeWidth={strokeWidth ?? STROKE[weight]}
        aria-label={alt}
        style={mirrored ? { transform: "scaleX(-1)", ...style } : style}
        {...rest}
      />
    );
  });
  Wrapped.displayName = name;
  return Wrapped as unknown as Icon;
}

// Phosphor name to Lucide glyph.
export const ArrowRight: Icon = adapt(LuArrowRight, "ArrowRight");
export const ArrowLeft: Icon = adapt(LuArrowLeft, "ArrowLeft");
export const CaretRight: Icon = adapt(LuChevronRight, "CaretRight");
export const ArrowsClockwise: Icon = adapt(LuRefreshCw, "ArrowsClockwise");
export const ChatCircleText: Icon = adapt(LuMessageSquareText, "ChatCircleText");
export const CheckCircle: Icon = adapt(LuCircleCheck, "CheckCircle");
export const Chart: Icon = adapt(LuChartNoAxesCombined, "Chart");
export const Circuitry: Icon = adapt(LuCircuitBoard, "Circuitry");
export const Coins: Icon = adapt(LuCoins, "Coins");
export const Compass: Icon = adapt(LuCompass, "Compass");
export const Copy: Icon = adapt(LuCopy, "Copy");
export const Cpu: Icon = adapt(LuCpu, "Cpu");
export const Database: Icon = adapt(LuDatabase, "Database");
export const Desktop: Icon = adapt(LuMonitor, "Desktop");
export const Download: Icon = adapt(LuDownload, "Download");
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
export const Landmark: Icon = adapt(LuLandmark, "Landmark");
export const Lightning: Icon = adapt(LuZap, "Lightning");
export const LinkSimple: Icon = adapt(LuLink, "LinkSimple");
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
export const Users: Icon = adapt(LuUsers, "Users");
export const WalletCards: Icon = adapt(LuWalletCards, "WalletCards");
export const Wrench: Icon = adapt(LuWrench, "Wrench");
export const WarningCircle: Icon = adapt(LuCircleAlert, "WarningCircle");
export const Waveform: Icon = adapt(LuAudioLines, "Waveform");
export const X: Icon = adapt(LuX, "X");
