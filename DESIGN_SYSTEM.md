# UI/UX DESIGN SYSTEM & VISUAL RULES: "PITVOICE" / RACEENG AI

> **Motorsport Precision Dark Design System**  
> Tailored for Sim-Rig Environments, Overlay HUD, Desktop Launcher, and Second-Screen Web Dashboards. Designed to perfectly harmonize with the official headset squircle emblem (Racing Red & Electric Cyan with audio waveform).

---

## 1. Color Palette (Strict Dark Mode / Sim-Rig Optimized)
Never use light mode or pure `#FFFFFF` backgrounds. Use deep carbon tones to eliminate glare during night races in dark sim-rig setups:

### Backgrounds & Surfaces
| Token | Hex Value | Purpose / Notes |
| :--- | :--- | :--- |
| `bg-canvas` | `#0B0D10` | Deep Obsidian. Main app & canvas background. |
| `bg-surface` | `#13161C` | Matte Carbon Dark. Cards, panels, sidebar (subtle 3% carbon weave). |
| `bg-elevated`| `#1C2029` | Gunmetal Grey. Modals, active hover states, input fields. |
| `border-subtle` | `#242933` | 1px solid hairline dividers & component borders. |

### Brand & Interactive Accents (Sampled directly from Logo)
| Token | Hex Value | Hover / Glow | Purpose |
| :--- | :--- | :--- | :--- |
| `accent-cyan` | `#00D8FF` | Hover: `#33E0FF`<br>Glow: `rgba(0, 216, 255, 0.15)` | Primary AI state, telemetry highlights, active nav. |
| `accent-red` | `#FF1E27` | Hover: `#FF424A`<br>Glow: `rgba(255, 30, 39, 0.15)` | PTT live microphone, critical alarms, "BOX BOX" alert. |
| `brand-gradient` | `linear-gradient(90deg, #FF1E27 0%, #00D8FF 100%)` | Center audio waveform, active progress & RPM meters. |

### Typography Colors
| Token | Hex Value | Role |
| :--- | :--- | :--- |
| `text-primary` | `#F4F6F9` | Headings, key numeric values (sampled from mic boom). |
| `text-secondary` | `#949BA8` | Descriptions, transcript logs, field labels. |
| `text-muted` | `#5A6270` | Micro units, placeholders, disabled states. |

### Semantic Racing Status Colors
| State | Hex Value | Trigger Condition in Telemetry |
| :--- | :--- | :--- |
| `status-optimal` | `#00E676` | Ideal Tyre PSI (26.8–27.2 PSI), Brake temp in window, Telemetry live. |
| `status-warning` | `#FFB300` | Marginal fuel reserve (<3 laps), tyre wear >60%, rain in 5m. |
| `status-danger` | `#FF1E27` | Pit speed penalty, tyre puncture, session disconnected. |

---

## 2. Typography Rules (Racing + Minimalist)

### Font Families
```css
/* Display & Technical Headings */
font-family: 'Rajdhani', 'Space Grotesk', sans-serif;

/* Clean UI & Communication Body */
font-family: 'Inter', sans-serif;

/* High-Precision Telemetry Numbers (Fixed Width tabular-nums) */
font-family: 'JetBrains Mono', monospace;
font-variant-numeric: tabular-nums;
```

### Hierarchy & Scale Table
| Component | Font Family | Size | Weight | Line Height | Tracking | Text Transform |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Hero Telemetry** (Speed, Gear, Fuel Laps) | `JetBrains Mono` | `36px–48px` (`2.25–3rem`) | `700` Bold | `1.1` | `normal` | None (`tabular-nums`) |
| **App Header (`H1`)** | `Rajdhani` | `22px–24px` (`1.375–1.5rem`) | `700` Bold | `1.2` | `+0.04em` | `UPPERCASE` |
| **Card / Section Title (`H2`)** | `Rajdhani` | `16px` (`1rem`) | `600` SemiBold | `1.3` | `+0.03em` | `UPPERCASE` |
| **Navigation / Menu Items** | `Inter` | `14px` (`0.875rem`) | `500` Medium | `1.4` | `normal` | None |
| **Body / Radio Transcripts** | `Inter` | `14px` (`0.875rem`) | `400` Regular | `1.5` | `normal` | None |
| **Micro Labels & Units** (PSI, L/LAP, LAPS) | `Inter` | `11px–12px` (`0.6875–0.75rem`) | `600` SemiBold | `1.2` | `+0.08em` | `UPPERCASE` |

---

## 3. Layout, Shapes & Component Rules

### Corner Radius (Squircle-Inspired)
* **`8px` (`rounded-lg`):** Telemetry cards, main dashboard panels, modal containers.
* **`6px` (`rounded-md`):** Buttons, status badges, dropdowns, inputs.
* **`4px` (`rounded`):** Micro tags, small telemetry delta pills.

### Minimalist Borders Over Heavy Shadows
* Never use heavy, muddy drop shadows that wash out in sim-rig dark rooms.
* Define depth using sharp `1px solid #242933` borders on `#13161C` surfaces over `#0B0D10` canvas.
* Subtle ambient glows are reserved strictly for active states (`rgba(0, 216, 255, 0.15)` or `rgba(255, 30, 39, 0.15)`).

### Master System Switch (START / STOP) vs Push-to-Talk (PTT)
* **Peran Tombol START / STOP:** Merupakan **Master Switch** untuk menyalakan/mematikan seluruh *sub-system* Race AI (Shared Memory provider, Telemetry processing, LLM reasoning engine, Proactive safety guard, audio output stream). Tombol ini **BUKAN** tombol PTT.
* **Peran Push-to-Talk (PTT):** Mengaktifkan mikrofon pengemudi untuk bertanya ke Race Engineer. PTT dioperasikan secara terpisah lewat tombol fisik roda setir (*steering wheel face button / paddle*), controller gamepad, atau Spacebar keyboard seperti yang dikonfigurasi pada menu *Settings*.
* **Status Visual Master Switch:**
  * **Standby / Off (START):** Warna Solid Racing Blue (`#0066FF`), teks tebal `START`, tanpa dot/lingkaran. Subtext `ENGINE STATUS: STANDBY (OFF)`.
  * **Active / Online (STOP):** Warna Solid Racing Red (`#FF1E27`), teks tebal `STOP` dengan animasi pulsasi aktif. Subtext `ENGINE STATUS: ONLINE (ACTIVE)`. Sesi AI aktif menerima komando radio dan membaca telemetri secara live.

### Signature Audio Waveform Component
* **Driver Speaking (Mic Live):** Animated vertical audio equalizer bars glowing in **Racing Red (`#FF1E27`)**.
* **AI Race Engineer Speaking:** Animated vertical audio equalizer bars glowing in **Electric Cyan (`#00D8FF`)** or the dual **Red-to-Cyan Gradient**.
* **Idle State:** Muted subtle static bars in `rgba(90, 98, 112, 0.3)`.

### High-Contrast Telemetry Scannability
* Dashboard cards require a minimum `16px` padding.
* Every metric pairs a muted `11px` uppercase label (`#949BA8` or `#5A6270`) on top with a prominent bold `#F4F6F9` numeric value below.
* Zero horizontal jitter on live updates via `font-variant-numeric: tabular-nums;`.
