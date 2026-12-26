import { useLayoutEffect, useRef, useState } from "react";
import { useToast } from "@/components/ui/Toast";

export function useDraftCopy(text: string) {
  const { toast } = useToast();
  const [copied, setCopied] = useState(false);
  const attempt = useRef<symbol | null>(null);
  const timer = useRef<number | undefined>(undefined);

  useLayoutEffect(() => {
    setCopied(false);
    return () => {
      // An in-flight clipboard request may finish after an edit or navigation.
      attempt.current = null;
      window.clearTimeout(timer.current);
    };
  }, [text]);

  function resetCopy() {
    attempt.current = null;
    window.clearTimeout(timer.current);
    setCopied(false);
  }

  async function copy() {
    resetCopy();
    const id = Symbol();
    attempt.current = id;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      if (id === attempt.current) {
        toast(
          "Could not copy the draft. Select the text and copy it manually.",
          "error",
        );
      }
      return;
    }
    if (id !== attempt.current) return;
    setCopied(true);
    toast("Draft copied to clipboard.", "success");
    timer.current = window.setTimeout(() => setCopied(false), 2000);
  }

  return { copy, copied, resetCopy };
}
