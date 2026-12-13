# Veritas Cam Design System Contract

## 1. Aesthetic Material Lock
- **Chosen Material**: Warm Tactile Neo-Pop / Pastel Wallet Cards (inspired by `https://hellomy.vip/`).
- **Single-Material Rule**: Do not mix conflicting visual languages (no generic gray-card SaaS presets, no purple-blue glow gradients, no hand-drawn sketchy chrome overlays, no liquid/goo filters, no glassmorphism neon HUD bloat).

## 2. Color Tokens

### Default Light Theme (`:root`)
- Canvas & Surfaces:
  - `--bg`: `#fff9f1` (warm ivory canvas)
  - `--rail`: `#fbf3e7` (session sidebar)
  - `--card`: `#ffffff` (elevated studio card)
  - `--secondary`: `#f7efe3` (segmented control track & table header)
  - `--input-bg`: `#fcf6ed` / `--scope-bg`: `#fffcf7`
- Ink & Borders:
  - `--fg`: `#201c30` (deep plum ink)
  - `--fg-soft`: `#3c364f` / `--muted`: `#6c6579`
  - `--border`: `#eee3d3` / `--border-hi`: `#dfd1bd` / `--edge`: `#201c30`
- Brand & Semantic Accents:
  - `--coral`: `#ff5b3d` / `--coral-strong`: `#d23a1c` / `--coral-shade`: `#a62a10` / `--sun`: `#ffc93e`
  - `--low`: `#1d7a4a` (`#edf7f1` fill, `#bfe5ce` border)
  - `--mod`: `#b4690e` (`#fbf4e8` fill, `#efd39e` border)
  - `--high`: `#d23a1c` (`#ffe3db` fill, `#f8b4a4` border)
- Five-Modality Pastel Wallet Tones:
  - Micro-expression: `--peach` (`#ffe4d6`, stroke `#e0483e`)
  - Ocular & Head: `--butter` (`#fff0c2`, stroke `#c97a00`)
  - rPPG Pulse: `--mint` (`#d8f3e5`, stroke `#138a5e`)
  - Audio Prosody: `--sky` (`#dcefff`, stroke `#1a73b8`)
  - Linguistic: `--lilac` (`#ece5ff`, stroke `#7c4dff`)

### Dark Theme (`html.dark`)
- Canvas & Surfaces: `--bg: #15121f`, `--rail: #1a1626`, `--card: #1f1b2d`, `--secondary: #2a2539`, `--scope-bg: #13101d`
- Ink & Borders: `--fg: #f4effa`, `--muted: #aaa2b8`, `--border: #322c43`, `--edge: #534a6e`
- Jewel Wallet Tones: `--peach: #40291f`, `--butter: #3b3020`, `--mint: #1c3a2d`, `--sky: #1a3049`, `--lilac: #2b2550`

## 3. Typography & Anti-Slop Constraints
- **Font Stack**: `--font-sans` MUST NOT use `"Inter"`. Use crisp system CJK & geometric sans stacks (`"Geist Variable", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif`) paired with monospace tabular figures (`tabular-nums`) for timecodes, BPM, F0, and scores.
- Headings use `text-wrap: balance`; short body copy uses `text-wrap: pretty`.
- Avoid pill-inside-pill nesting, duplicated copy across adjacent regions, or watermark-over-label collisions.

## 4. Button & Control Hierarchy
1. **Primary CTA (`.btn-primary`, `.btn-coral`)**: Solid `--coral-strong` tactile 3D pill with `--coral-shade` press offset. Limit to one primary action per panel/cluster.
2. **Major Secondary (`.btn-secondary`)**: High-contrast `--card` pill with `--edge` border + offset shadow (`一键演示样本`, `科学原理与指标`, `选择文件`, `导出报告`).
3. **Utility & Transport Micro-Controls (`.btn-ctrl`)**: Crisp `1px solid var(--border-hi)` warm hairline pill for `-1s`, `+1s`, `追踪框`, `跳至基线`, and `设为基线` so control bars stay single-row on desktop viewports.

## 5. Modern Web Platform Contract
- Modal dialogs (`#confirmModal`) and slide-over guide drawers (`#guideDrawer`) use native `<dialog>` with `.showModal()` / `.close()`, `::backdrop`, `@starting-style`, and `transition-behavior: allow-discrete`.
- Responsive card/monitor adaptation uses CSS Container Queries (`@container`) alongside layout breakpoints.
- Light/Dark theme toggles and studio/workbench view switches use the View Transitions API guarded by `prefers-reduced-motion: reduce`.
- Live progress & alerts announce via `role="status"` (`aria-live="polite"`) and `role="alert"` (`aria-live="assertive"`).
- Scrollable containers use `overscroll-behavior: contain`.
- Strict offline policy: **zero** external `https://` assets or CDNs in web UI or exported `report.py` HTML.
