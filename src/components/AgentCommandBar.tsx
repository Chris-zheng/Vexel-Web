import { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  Eye,
  KeyRound,
  Loader2,
  Send,
  Settings2,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import type {
  LLMProviderConfig,
  LLMProviderId,
  LLMProviderInfo,
  Lang,
  PlanProposal,
} from '../types/vexel';
import { useClickOutside } from '../hooks/useClickOutside';

interface AgentCommandBarProps {
  open: boolean;
  onClose: () => void;
  lang: Lang;
  offlinePolicy: boolean;
  aiLoading: boolean;
  plan: PlanProposal | null;
  providers: LLMProviderInfo[];
  providerConfig: LLMProviderConfig;
  onChangeProviderConfig: (cfg: LLMProviderConfig) => void;
  onSubmitGoal: (goal: string, sendImage: boolean) => Promise<void>;
}

const DEFAULT_FALLBACK_PROVIDERS: LLMProviderInfo[] = [
  {
    id: 'gemini',
    name: 'Google Gemini',
    envVar: 'GEMINI_API_KEY',
    configured: false,
    supportsVision: true,
    defaultModel: 'gemini-4-hydrogen',
    models: ['gemini-4-hydrogen', 'gemini-2.5-flash', 'gemini-2.5-pro'],
    noteZh: '视觉识别与确定性工作流规划',
    noteEn: 'Vision + deterministic workflow planner',
  },
  {
    id: 'claude',
    name: 'Anthropic Claude',
    envVar: 'ANTHROPIC_API_KEY',
    configured: false,
    supportsVision: true,
    defaultModel: 'claude-sonnet-4-20250514',
    models: ['claude-sonnet-4-20250514', 'claude-3-7-sonnet-latest', 'claude-3-5-haiku-latest'],
    noteZh: '多模态显微图像理解',
    noteEn: 'Multimodal microscopy reasoning',
  },
  {
    id: 'deepseek',
    name: 'DeepSeek',
    envVar: 'DEEPSEEK_API_KEY',
    configured: false,
    supportsVision: false,
    defaultModel: 'deepseek-chat',
    models: ['deepseek-chat', 'deepseek-reasoner'],
    noteZh: '中文工作流编排与参数优化',
    noteEn: 'Fast workflow planning & parameter optimization',
  },
  {
    id: 'openai',
    name: 'OpenAI / Compatible',
    envVar: 'OPENAI_API_KEY',
    configured: false,
    supportsVision: true,
    defaultModel: 'gpt-4.1-mini',
    models: ['gpt-4.1-mini', 'gpt-4o', 'o4-mini'],
    noteZh: 'OpenAI 及兼容网关',
    noteEn: 'OpenAI or compatible gateway',
  },
  {
    id: 'ollama',
    name: 'Local Ollama',
    envVar: 'OLLAMA_BASE_URL',
    configured: true,
    supportsVision: false,
    defaultModel: 'qwen2.5:14b',
    models: ['qwen2.5:14b', 'llama3.2:latest', 'deepseek-r1:14b'],
    noteZh: '本地离线推理',
    noteEn: 'Air-gapped local inference',
  },
];

/**
 * Scheme A: Zero-footprint collapsible Ctrl+K floating AI command palette.
 * No permanent header row and no verbose suggestion text buttons.
 */
export function AgentCommandBar({
  open,
  onClose,
  lang,
  offlinePolicy,
  aiLoading,
  plan,
  providers,
  providerConfig,
  onChangeProviderConfig,
  onSubmitGoal,
}: AgentCommandBarProps) {
  const [goal, setGoal] = useState('');
  const [sendImage, setSendImage] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const settingsTriggerRef = useRef<HTMLButtonElement>(null);
  const settingsPopoverRef = useRef<HTMLDivElement>(null);

  useClickOutside(settingsOpen, [settingsTriggerRef, settingsPopoverRef], () =>
    setSettingsOpen(false)
  );

  useEffect(() => {
    if (open) {
      window.setTimeout(() => inputRef.current?.focus(), 20);
    } else {
      setSettingsOpen(false);
    }
  }, [open]);

  if (!open) return null;

  const catalog = providers.length > 0 ? providers : DEFAULT_FALLBACK_PROVIDERS;
  const activeProvider =
    catalog.find((p) => p.id === providerConfig.provider) ?? catalog[0];

  const handleSelectProvider = (id: LLMProviderId) => {
    const info = catalog.find((p) => p.id === id);
    if (!info) return;
    onChangeProviderConfig({
      ...providerConfig,
      provider: id,
      model: info.defaultModel,
    });
    if (!info.supportsVision) setSendImage(false);
  };

  const handleSubmit = async () => {
    const q = goal.trim();
    if (!q || aiLoading) return;
    await onSubmitGoal(q, sendImage && activeProvider.supportsVision && !offlinePolicy);
    setGoal('');
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/35 flex items-start justify-center pt-14 px-4"
      role="dialog"
      aria-modal="true"
      aria-label={lang === 'zh' ? 'AI 自然语言指令面板' : 'AI Command Palette'}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="relative w-full max-w-2xl rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-[#0E1422] shadow-2xl p-3 space-y-2">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleSubmit();
          }}
          className="flex items-center gap-2"
        >
          <div className="relative flex-1 min-w-0">
            <Sparkles className="w-4 h-4 text-blue-600 dark:text-cyan-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              ref={inputRef}
              type="text"
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              placeholder={
                lang === 'zh' ? '输入工作流自然语言指令…' : 'Enter workflow command…'
              }
              className="w-full h-9 pl-9 pr-3 rounded-md border border-slate-300 dark:border-slate-600 bg-white dark:bg-[#070B14] text-[13px] text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:border-blue-600 dark:focus:border-cyan-400"
            />
          </div>

          <button
            type="button"
            disabled={offlinePolicy || !activeProvider.supportsVision}
            onClick={() => setSendImage((v) => !v)}
            title={
              !activeProvider.supportsVision
                ? lang === 'zh'
                  ? '当前模型不支持视觉输入'
                  : 'Selected provider is text-only'
                : lang === 'zh'
                ? '附带当前图像给视觉模型'
                : 'Attach current image for vision reasoning'
            }
            className={`h-9 px-2.5 rounded-md border text-[11.5px] font-medium flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer disabled:opacity-40 ${
              sendImage && activeProvider.supportsVision && !offlinePolicy
                ? 'border-blue-600 dark:border-cyan-400 bg-blue-600/12 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200'
                : 'border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-800/90 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>{lang === 'zh' ? '看图' : 'Vision'}</span>
          </button>

          <button
            ref={settingsTriggerRef}
            type="button"
            onClick={() => setSettingsOpen((v) => !v)}
            title={`${activeProvider.name} · ${providerConfig.model}`}
            className={`h-9 px-2.5 rounded-md border text-[11.5px] font-medium flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
              settingsOpen
                ? 'border-blue-600 dark:border-cyan-400 bg-blue-600/12 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200'
                : 'border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-800/90 hover:border-blue-500 dark:hover:border-cyan-400 text-slate-700 dark:text-slate-200'
            }`}
          >
            <Settings2 className="w-3.5 h-3.5" />
            <span className="hidden sm:inline font-mono text-[11px] max-w-[96px] truncate">
              {activeProvider.id}
            </span>
            <ChevronDown className="w-3 h-3 opacity-75" />
          </button>

          <button
            type="submit"
            disabled={aiLoading || !goal.trim()}
            className="h-9 px-3.5 rounded-md bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 text-[12.5px] font-semibold flex items-center gap-1.5 whitespace-nowrap shrink-0 disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
          >
            {aiLoading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Send className="w-3.5 h-3.5" />
            )}
            <span>{aiLoading ? (lang === 'zh' ? '规划中' : 'Planning') : lang === 'zh' ? '执行' : 'Run'}</span>
          </button>

          <button
            type="button"
            onClick={onClose}
            aria-label={lang === 'zh' ? '关闭' : 'Close'}
            className="h-9 w-8 rounded-md text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 flex items-center justify-center shrink-0 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </form>

        <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-slate-500 dark:text-slate-400 px-0.5">
          <span className="truncate">
            {activeProvider.name} · {providerConfig.model}
            {offlinePolicy
              ? lang === 'zh'
                ? ' · 离线规则'
                : ' · Local Rules'
              : ''}
          </span>
          <span className="shrink-0">Enter ↵ · Esc</span>
        </div>

        {plan?.fallbackNotice && (
          <div className="text-[11px] font-mono text-amber-600 dark:text-amber-400 flex items-center gap-1.5 truncate px-0.5">
            <span>▲</span>
            <span className="truncate">{plan.fallbackNotice}</span>
          </div>
        )}

        {/* Multi-LLM Provider & Server-Side Secret Configuration Popover */}
        {settingsOpen && (
          <div
            ref={settingsPopoverRef}
            className="absolute right-3 top-14 w-[390px] max-w-[calc(100vw-2rem)] rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-[#111827] shadow-2xl p-4 space-y-3 z-50 text-[12px]"
          >
            <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-200 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-900 dark:text-slate-100">
                <Settings2 className="w-4 h-4 text-blue-600 dark:text-cyan-400" />
                <span>{lang === 'zh' ? 'LLM 提供商与模型' : 'LLM Provider & Model'}</span>
              </div>
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="divide-y divide-slate-200 dark:divide-slate-800 border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
              {catalog.map((p) => {
                const selected = p.id === providerConfig.provider;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => handleSelectProvider(p.id)}
                    className={`w-full px-3 py-2 text-left flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                      selected
                        ? 'bg-blue-50/90 dark:bg-cyan-500/15'
                        : 'bg-white dark:bg-[#0D121F] hover:bg-slate-50 dark:hover:bg-slate-800/50'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`font-semibold ${
                            selected
                              ? 'text-blue-700 dark:text-cyan-300'
                              : 'text-slate-900 dark:text-slate-100'
                          }`}
                        >
                          {p.name}
                        </span>
                        {p.supportsVision && (
                          <span className="text-[10px] font-mono text-slate-400">· Vision</span>
                        )}
                      </div>
                      <div className="text-[10.5px] text-slate-500 dark:text-slate-400 truncate">
                        {lang === 'zh' ? p.noteZh : p.noteEn}
                      </div>
                    </div>
                    <span
                      className={`text-[10.5px] font-mono shrink-0 ${
                        p.configured
                          ? 'text-emerald-600 dark:text-emerald-400'
                          : 'text-amber-600 dark:text-amber-400'
                      }`}
                    >
                      {p.configured
                        ? lang === 'zh'
                          ? '● 已配置'
                          : '● Ready'
                        : `▲ ${p.envVar}`}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="space-y-1.5">
              <label className="text-[11px] font-semibold text-slate-500 block">
                {lang === 'zh' ? '模型版本 (Model ID)' : 'Model ID'}
              </label>
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={
                    activeProvider.models.includes(providerConfig.model)
                      ? providerConfig.model
                      : '__custom__'
                  }
                  onChange={(e) => {
                    if (e.target.value !== '__custom__') {
                      onChangeProviderConfig({ ...providerConfig, model: e.target.value });
                    }
                  }}
                  className="h-8 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono text-[11.5px] text-slate-900 dark:text-slate-100"
                >
                  {activeProvider.models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                  <option value="__custom__">
                    {lang === 'zh' ? '自定义…' : 'Custom…'}
                  </option>
                </select>
                <input
                  type="text"
                  value={providerConfig.model}
                  onChange={(e) =>
                    onChangeProviderConfig({ ...providerConfig, model: e.target.value })
                  }
                  placeholder={activeProvider.defaultModel}
                  className="h-8 px-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono text-[11.5px] text-slate-900 dark:text-slate-100"
                />
              </div>
            </div>

            {providerConfig.provider === 'ollama' && (
              <div className="space-y-1">
                <label className="text-[11px] font-semibold text-slate-500 block">
                  {lang === 'zh' ? '本地 Ollama 地址' : 'Local Ollama Base URL'}
                </label>
                <input
                  type="text"
                  value={providerConfig.ollamaBaseUrl ?? 'http://127.0.0.1:11434'}
                  onChange={(e) =>
                    onChangeProviderConfig({ ...providerConfig, ollamaBaseUrl: e.target.value })
                  }
                  placeholder="http://127.0.0.1:11434"
                  className="w-full h-8 px-2.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 font-mono text-[11.5px] text-slate-900 dark:text-slate-100"
                />
              </div>
            )}

            <div className="p-2 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900/60 flex items-center justify-between gap-2 text-[10.5px] font-mono">
              <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300 truncate">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400 shrink-0" />
                <KeyRound className="w-3 h-3 shrink-0" />
                <span className="truncate">{activeProvider.envVar}</span>
              </span>
              <span className="text-slate-500 dark:text-slate-400 shrink-0">
                {activeProvider.configured
                  ? lang === 'zh'
                    ? '已配置'
                    : 'Configured'
                  : lang === 'zh'
                  ? '本地规则回退'
                  : 'Rules fallback'}
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
