# UI/UX DESIGN SYSTEM & VISUAL RULES: "PITVOICE" / RACEENG AI

> **Motorsport Precision Dark Design System**  
> Tailored for Sim-Rig Environments, Overlay HUD, Desktop Launcher, and Second-Screen Web Dashboards. Designed to perfectly harmonize with the official headset squircle emblem (Racing Red on dark carbon fiber with audio waveform).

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
| `accent-orange` | `#FF8000` | Hover: `#FFA033`<br>Glow: `rgba(255, 128, 0, 0.2)` | Primary AI state, telemetry highlights, active nav, master START switch. |
| `accent-alarm` | `#FF1E27` | Hover: `#FF424A`<br>Glow: `rgba(255, 30, 39, 0.15)` | PTT live microphone, critical alarms, "BOX BOX" alert. |
| `brand-gradient` | `linear-gradient(90deg, #FF1E27 0%, #FF8000 100%)` | Center audio waveform, active progress & RPM meters. |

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
  * **Standby / Off (START):** Warna Solid Racing Orange (`#FF8000`), teks tebal `START`, tanpa dot/lingkaran. Subtext `ENGINE STATUS: STOPPED`.
  * **Active / Online (STOP):** Warna Solid Industrial Gray (`#242933` / border `#3E4659`), teks tebal `STOP`. Subtext `ENGINE STATUS: RUNNING`. Sesi AI aktif menerima komando radio dan membaca telemetri secara live.

### Signature Audio Waveform Component
* **Driver Speaking (Mic Live):** Animated vertical audio equalizer bars glowing in **Racing Red (`#FF1E27`)**.
* **AI Race Engineer Speaking:** Animated vertical audio equalizer bars glowing in **Racing Orange (`#FF8000`)** or the dual **Red-to-Orange Gradient**.
* **Idle State:** Muted subtle static bars in `rgba(90, 98, 112, 0.3)`.

### High-Contrast Telemetry Scannability
* Dashboard cards require a minimum `16px` padding.
* Every metric pairs a muted `11px` uppercase label (`#949BA8` or `#5A6270`) on top with a prominent bold `#F4F6F9` numeric value below.
* Zero horizontal jitter on live updates via `font-variant-numeric: tabular-nums;`.

---

## 4. Sidebar Information Architecture (Strict 4-Menu Layout)
Sidebar aplikasi dirancang minimalis tanpa icon, tanpa nomor, dan tanpa elemen dekoratif berlebih. Terdiri dari tepat 4 menu navigasi:

1. **`Dashboard`**:
   * **Status Game:** Koneksi Assetto Corsa Competizione via Shared Memory (`Local\acpmf_physics`, 400Hz), nama sirkuit aktif (*Monza*), dan mobil balap (*Ferrari 296 GT3*).
   * **Microphone:** Input stream audio (`sounddevice.InputStream` 16 kHz Float32 PCM), 300ms pre-roll RAM buffer, dan status aktif.
   * **Jenis Suara:** Profil suara neural Edge-TTS aktif (misal `en-GB-RyanNeural`), karakter suara, dan tombol interaktif "Dengar Suara AI".
   * **Radio Button (PTT):** Penugasan tombol PTT fisik aktif (misal *Wheel Button Index 2* pada Moza/Fanatec), mode single hold, dan keyboard fallback.
   * **Jenis AI:** Mesin penalaran ganda (0ms Local Regex Fast-Path + Groq Llama 3.3 70B Versatile, latensi <500ms).
   * **Nama Race Engineer:** Identitas race engineer (misal *Peter "Bono" Bonnington / Ryan*), style respons singkat <2 detik, dan team radio channel.
   * **History Last Session:** Ringkasan lengkap sesi balap sebelumnya (Best lap, average pace, total laps, bensin terpakai, pit stop, top speed) dan tabel telemetri 5 lap terakhir.

2. **`Race`**:
   * **Informasi Race Sedang Berlangsung:** Speedometer GPS, Sequential Gear, Dynamic RPM bar, Fuel tank & lap estimator, 4-wheel tyre pressure & brake temperature matrix (FL/FR/RL/RR dengan GT3 dry window 26.8–27.2 PSI), dan Driver Safety Guard indicator.
   * **Percakapan Radio:** Transkrip percakapan radio real-time antara Driver dan Race Engineer, quick prompt buttons untuk tes cepat suara radio, serta visualisasi latensi dan audio playback neural.

3. **`Analysis`**:
   * **Analisis Race Sedang Berlangsung:** Kurva degradasi & suhu ban, konsumsi bahan bakar aktual vs target stint, jendela pit stop dinamis & rekomendasi overcut, serta profil lateral G-force dan beban pengereman.
   * **Analisis History Race:** Evaluasi sektor (S1, S2, S3) dan perbandingan *Theoretical Best Lap* vs *Actual Best Lap*, skor konsistensi ritme balap (98.4% Grade A+), serta tabel telemetri historis komparasi pit stop stint.

4. **`Setting`**:
   * **Controller & PTT Binding:** Deteksi tombol setir/gamepad interaktif (*Direct Hardware Listening Mode*), pemilihan controller device, dan trigger mode.
   * **Karakter Suara:** Dropdown pemilih suara race engineer (Ryan, Thomas, Christopher, Brian) dan tombol preview audio.
   * **Audio DSP & Ducking:** Slider game ducking volume (penurunan volume game saat radio berbicara), efek suara klik squelch radio analog VHF, dan tombol tes audio.
   * **AI & Telemetry Config:** Pengaturan Groq Llama 3.3 70B, saklar 0ms Local Fast-Path, ambang batas Driver Safety Guard (G-force & rem), dan preferensi bahasa (English / Bilingual ID).

