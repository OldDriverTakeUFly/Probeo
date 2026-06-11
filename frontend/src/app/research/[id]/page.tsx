"use client";

import { useEffect, useState, use, useMemo } from "react";
import Link from "next/link";
import Markdown from "react-markdown";
import type { Components } from "react-markdown";

const API_BASE = "http://localhost:8000";

const STEPS = [
  "问题分析",
  "资料搜索",
  "深度分析",
  "报告生成",
  "质量审核",
  "完成",
];

interface SSEEvent {
  stage: string;
  message: string;
  progress_pct: number;
}

interface Source {
  url: string;
  title: string;
  snippet?: string;
}

interface QualityVerdict {
  passed: boolean;
  feedback: string;
  confidence: number;
  needs_revision_fields: string[];
}

interface ReportMetadata {
  token_usage: number;
  elapsed_seconds: number;
  source_count: number;
  cost_yuan: number;
}

export default function ResearchPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = use(params);
  const [currentStep, setCurrentStep] = useState(0);
  const [statusMessage, setStatusMessage] = useState("正在连接...");
  const [progress, setProgress] = useState(0);
  const [report, setReport] = useState<string | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [metadata, setMetadata] = useState<ReportMetadata | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [completed, setCompleted] = useState(false);

  useEffect(() => {
    const es = new EventSource(`${API_BASE}/api/research/${id}/stream`);

    const stageMap: Record<string, number> = {
      decomposing: 0,
      searching: 1,
      analyzing: 2,
      generating: 3,
      reviewing: 4,
      completed: 5,
    };

    es.onmessage = (event) => {
      try {
        const data: SSEEvent = JSON.parse(event.data);

        if (data.stage === "error") {
          setError(data.message || "研究过程中发生错误");
          es.close();
          return;
        }

        const step = stageMap[data.stage];
        if (step !== undefined) setCurrentStep(step);
        setStatusMessage(data.message);
        setProgress(data.progress_pct);
      } catch {
        // Ignore malformed events
      }
    };

    es.onerror = () => {
      es.close();
      fetchResult();
    };

    async function fetchResult() {
      try {
        const res = await fetch(`${API_BASE}/api/research/${id}`);
        if (!res.ok) throw new Error(`获取报告失败 (${res.status})`);

        const data = await res.json();

        if (data.status === "completed" && data.result) {
          const r = data.result;
          setReport(r.report || "");
          setSources(r.sources || []);
          setMetadata(r.metadata || null);

          const verdict: QualityVerdict | null = r.quality_verdict;
          setConfidence(verdict?.confidence ?? null);

          setCurrentStep(5);
          setProgress(1);
          setStatusMessage("研究完成");
          setCompleted(true);
        } else if (data.status === "failed" || data.status === "error") {
          setError(data.error || "研究过程中发生错误，请重试。");
        } else {
          setTimeout(fetchResult, 2000);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "获取报告失败");
      }
    }

    return () => {
      es.close();
    };
  }, [id]);

  const sourceUrlMap = useMemo(() => {
    const map = new Map<number, string>();
    sources.forEach((s, i) => map.set(i + 1, s.url));
    return map;
  }, [sources]);

  const markdownComponents: Components = useMemo(
    () => ({
      sup: ({ children, ...props }) => <sup {...props}>{children}</sup>,
      a: ({ href, children, ...props }) => {
        const citationMatch = href?.match(/^#source-(\d+)$/);
        if (citationMatch) {
          const idx = Number(citationMatch[1]);
          const url = sourceUrlMap.get(idx);
          return (
            <span className="citation-marker inline-flex items-center">
              <a
                href={url || href}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-zinc-900 px-1.5 text-[10px] font-bold leading-none text-white no-underline hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
                {...props}
              >
                {children}
              </a>
              {url && (
                <span className="citation-tooltip rounded-lg bg-zinc-800 px-3 py-2 text-xs text-zinc-100 shadow-lg dark:bg-zinc-200 dark:text-zinc-800">
                  {url}
                </span>
              )}
            </span>
          );
        }
        return (
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="font-medium text-zinc-900 underline decoration-zinc-300 underline-offset-2 hover:decoration-zinc-900 dark:text-zinc-100 dark:decoration-zinc-600 dark:hover:decoration-zinc-100"
            {...props}
          >
            {children}
          </a>
        );
      },
    }),
    [sourceUrlMap]
  );

  const confidenceColor =
    confidence !== null
      ? confidence >= 0.7
        ? "text-emerald-600 dark:text-emerald-400"
        : confidence >= 0.4
          ? "text-amber-600 dark:text-amber-400"
          : "text-red-600 dark:text-red-400"
      : "";

  const confidenceBg =
    confidence !== null
      ? confidence >= 0.7
        ? "bg-emerald-50 dark:bg-emerald-950/30"
        : confidence >= 0.4
          ? "bg-amber-50 dark:bg-amber-950/30"
          : "bg-red-50 dark:bg-red-950/30"
      : "";

  const progressPct = Math.round(progress * 100);

  return (
    <div className="min-h-screen bg-zinc-50 dark:bg-zinc-950">
      {/* Top bar */}
      <header className="border-b border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-900">
        <div className="mx-auto flex h-14 max-w-4xl items-center px-4">
          <Link
            href="/"
            className="text-sm font-medium text-zinc-500 transition-colors hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
          >
            ← 返回首页
          </Link>
          <span className="ml-auto text-sm text-zinc-400">
            会话: {id.slice(0, 8)}…
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-4xl px-4 py-8">
        {error ? (
          <div className="rounded-2xl border border-red-200 bg-white p-8 text-center shadow-sm dark:border-red-900 dark:bg-zinc-900">
            <p className="text-lg font-semibold text-red-700 dark:text-red-400">
              研究失败
            </p>
            <p className="mt-2 text-zinc-600 dark:text-zinc-400">{error}</p>
            <Link
              href="/"
              className="mt-6 inline-block rounded-xl bg-zinc-900 px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
            >
              重新开始
            </Link>
          </div>
        ) : !completed ? (
          /* ===== Progress section ===== */
          <div className="rounded-2xl border border-zinc-200 bg-white p-8 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
            <h2 className="mb-8 text-center text-xl font-bold text-zinc-900 dark:text-zinc-50">
              研究进行中…
            </h2>

            {/* Animated progress bar */}
            <div className="mb-2 h-2.5 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
              <div
                className="h-full rounded-full bg-zinc-900 transition-all duration-700 ease-out dark:bg-zinc-100"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <p className="mb-8 text-right text-xs font-medium text-zinc-400">
              {progressPct}%
            </p>

            {/* Step indicators */}
            <div className="grid grid-cols-6 gap-2">
              {STEPS.map((label, i) => {
                const isCompleted = i < currentStep;
                const isCurrent = i === currentStep;

                return (
                  <div
                    key={label}
                    className="flex flex-col items-center gap-2"
                  >
                    <div
                      className={`flex h-9 w-9 items-center justify-center rounded-full text-sm font-bold transition-all ${
                        isCompleted
                          ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
                          : isCurrent
                            ? "border-2 border-zinc-900 text-zinc-900 animate-step-pulse dark:border-zinc-100 dark:text-zinc-100"
                            : "bg-zinc-100 text-zinc-400 dark:bg-zinc-800 dark:text-zinc-600"
                      }`}
                    >
                      {isCompleted ? "✓" : i + 1}
                    </div>
                    <span
                      className={`text-center text-xs font-medium leading-tight ${
                        i <= currentStep
                          ? "text-zinc-900 dark:text-zinc-100"
                          : "text-zinc-400 dark:text-zinc-600"
                      }`}
                    >
                      {label}
                    </span>
                  </div>
                );
              })}
            </div>

            {/* Status message */}
            <p className="mt-8 text-center text-sm text-zinc-500 dark:text-zinc-400">
              {statusMessage}
            </p>
          </div>
        ) : (
          /* ===== Report section ===== */
          <>
            <article className="rounded-2xl border border-zinc-200 bg-white p-8 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
              <h2 className="mb-6 text-center text-xl font-bold text-zinc-900 dark:text-zinc-50">
                研究报告
              </h2>

              <div className="prose prose-zinc max-w-none dark:prose-invert prose-headings:font-bold prose-headings:tracking-tight prose-h2:mt-8 prose-h2:border-b prose-h2:border-zinc-200 prose-h2:pb-2 prose-h2:text-lg dark:prose-h2:border-zinc-700 prose-p:leading-7 prose-li:my-0.5 prose-blockquote:border-l-zinc-400 prose-blockquote:text-zinc-600 dark:prose-blockquote:text-zinc-400">
                <Markdown components={markdownComponents}>
                  {report}
                </Markdown>
              </div>
            </article>

            {/* Metadata section */}
            <div className="mt-4 grid grid-cols-3 gap-3">
              {/* Confidence */}
              <div
                className={`rounded-xl border border-zinc-200 p-4 text-center dark:border-zinc-800 ${confidenceBg}`}
              >
                <p className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
                  置信度评分
                </p>
                <p
                  className={`mt-1 text-2xl font-bold ${confidenceColor}`}
                >
                  {confidence !== null
                    ? `${Math.round(confidence * 100)}%`
                    : "—"}
                </p>
              </div>

              {/* Source count */}
              <div className="rounded-xl border border-zinc-200 bg-white p-4 text-center dark:border-zinc-800 dark:bg-zinc-900">
                <p className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
                  参考来源
                </p>
                <p className="mt-1 text-2xl font-bold text-zinc-900 dark:text-zinc-50">
                  {metadata?.source_count ?? sources.length} 条
                </p>
              </div>

              {/* Elapsed time */}
              <div className="rounded-xl border border-zinc-200 bg-white p-4 text-center dark:border-zinc-800 dark:bg-zinc-900">
                <p className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
                  研究耗时
                </p>
                <p className="mt-1 text-2xl font-bold text-zinc-900 dark:text-zinc-50">
                  {metadata?.elapsed_seconds != null
                    ? `${Math.round(metadata.elapsed_seconds)}s`
                    : "—"}
                </p>
              </div>
            </div>

            {/* Sources list */}
            {sources.length > 0 && (
              <div className="mt-4 rounded-2xl border border-zinc-200 bg-white p-6 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
                <h3 className="mb-4 text-sm font-bold text-zinc-900 dark:text-zinc-50">
                  参考来源
                </h3>
                <ol className="space-y-2">
                  {sources.map((s, i) => (
                    <li
                      key={s.url}
                      className="flex items-start gap-3 text-sm"
                    >
                      <span className="flex h-5 min-w-5 items-center justify-center rounded-full bg-zinc-100 text-[10px] font-bold text-zinc-600 dark:bg-zinc-800 dark:text-zinc-400">
                        {i + 1}
                      </span>
                      <div className="min-w-0">
                        <a
                          href={s.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="font-medium text-zinc-900 hover:underline dark:text-zinc-100"
                        >
                          {s.title || s.url}
                        </a>
                        {s.snippet && (
                          <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
                            {s.snippet}
                          </p>
                        )}
                      </div>
                    </li>
                  ))}
                </ol>
              </div>
            )}

            {/* New research button */}
            <div className="mt-6 text-center">
              <Link
                href="/"
                className="inline-block rounded-xl bg-zinc-900 px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
              >
                开始新的研究
              </Link>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
