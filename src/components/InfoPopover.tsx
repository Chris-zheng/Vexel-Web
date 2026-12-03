import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Info, X } from 'lucide-react';
import { useClickOutside } from '../hooks/useClickOutside';

interface InfoPopoverProps {
  title?: string;
  content: ReactNode;
  align?: 'left' | 'right';
  size?: 'xs' | 'sm';
  className?: string;
  ariaLabel?: string;
}

/**
 * Click-to-open (i) information popover.
 * Keeps explanatory copy hidden by default so scientific panels stay crisp and uncluttered.
 */
export function InfoPopover({
  title,
  content,
  align = 'right',
  size = 'xs',
  className = '',
  ariaLabel = 'Info',
}: InfoPopoverProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useClickOutside(open, [rootRef], () => setOpen(false));

  const iconDim = size === 'sm' ? 'w-3.5 h-3.5' : 'w-3 h-3';

  return (
    <div ref={rootRef} className={`relative inline-flex items-center shrink-0 ${className}`}>
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        aria-label={ariaLabel}
        aria-expanded={open}
        className={`inline-flex items-center justify-center rounded-full transition-colors ${
          size === 'sm' ? 'w-5 h-5' : 'w-4 h-4'
        } ${
          open
            ? 'bg-cyan-500/20 text-cyan-600 dark:text-cyan-300 border border-cyan-500/40'
            : 'text-slate-400 hover:text-cyan-600 dark:hover:text-cyan-300 hover:bg-slate-100 dark:hover:bg-slate-800'
        }`}
      >
        <Info className={iconDim} />
      </button>

      {open && (
        <div
          role="dialog"
          onClick={(e) => e.stopPropagation()}
          className={`absolute top-full mt-1.5 z-50 w-64 max-w-[82vw] rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 shadow-lg p-2.5 text-[11px] leading-relaxed text-slate-600 dark:text-slate-300 ${
            align === 'right' ? 'right-0' : 'left-0'
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            {title ? (
              <span className="font-semibold text-slate-800 dark:text-slate-100 text-[11px]">
                {title}
              </span>
            ) : (
              <span />
            )}
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="text-slate-400 hover:text-slate-600 dark:hover:text-slate-200 -mt-0.5 -mr-0.5 p-0.5 rounded"
              aria-label="Close"
            >
              <X className="w-3 h-3" />
            </button>
          </div>
          <div className={title ? 'mt-1' : ''}>{content}</div>
        </div>
      )}
    </div>
  );
}
