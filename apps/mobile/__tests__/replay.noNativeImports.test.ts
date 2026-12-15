/**
 * The recording-replay CLIs run the phone's REAL fast loop under plain Node
 * (tsx), where `react-native` / `expo-*` cannot even be parsed. A static
 * import of either anywhere in their module graph kills every replay
 * (scripts/recording_replay.py, scripts/coach_scorecard.py) with an esbuild
 * TransformError - and Jest cannot see it, because jest-expo transforms
 * react-native. languagePrefs.ts did exactly that from 1.20.0 until this test.
 *
 * So: walk the static import graph of each Node entry point and fail on any
 * eager native import. Lazy `require("react-native")` inside a function is
 * fine (defaultDeps.ts does that) and is not matched here.
 */
import * as fs from "fs";
import * as path from "path";

const SRC = path.join(__dirname, "..", "src");
const ENTRY_POINTS = ["live/replay/recordingReplay.ts", "live/replay/cli.ts"];
const NATIVE = /^(react-native|expo|@react-native|@expo)(\/|-|$)/;
const STATIC_IMPORT = /^\s*(?:import|export)\s+(type\s+)?(?:[^'"]*?\sfrom\s+)?['"]([^'"]+)['"]/gm;

function resolve(from: string, spec: string): string | null {
  const base = path.resolve(path.dirname(from), spec);
  for (const c of [`${base}.ts`, `${base}.tsx`, path.join(base, "index.ts"), path.join(base, "index.tsx")]) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

function nativeImports(entry: string): string[] {
  const seen = new Set<string>();
  const found: string[] = [];
  const walk = (file: string, chain: string[]) => {
    if (seen.has(file)) return;
    seen.add(file);
    const text = fs.readFileSync(file, "utf8");
    for (const m of text.matchAll(STATIC_IMPORT)) {
      if (m[1]) continue; // `import type` is erased
      const spec = m[2];
      if (spec.startsWith(".")) {
        const next = resolve(file, spec);
        if (next) walk(next, [...chain, path.relative(SRC, next)]);
      } else if (NATIVE.test(spec)) {
        found.push(`${spec} <- ${[...chain].reverse().join(" <- ")}`);
      }
    }
  };
  walk(path.join(SRC, entry), [entry]);
  return found;
}

describe("replay entry points load under plain Node", () => {
  it.each(ENTRY_POINTS)("%s reaches no eager react-native / expo import", (entry) => {
    expect(nativeImports(entry)).toEqual([]);
  });
});
