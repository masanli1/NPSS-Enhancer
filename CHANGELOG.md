# Changelog

## 3.5.0 — 2026-11-29

**C 加速**：把最热的 `extremum_position` 用 C 重写，端到端约 **2×**。

- `GUI/extremum.c`：与 numpy 版**逐字节一致**（一致性测试 0 处不一致）
- `GUI/build_extremum.sh`：一条命令编译（macOS 出 .dylib，其他出 .so）
- `GUI/fast_c.py`：ctypes 加载 + 运行时替换，找不到库时自动退回纯 Python
- 单核该函数 6.5×；端到端实测：Mac 1.98×、服务器 2.35×
- 打包版启动时自动启用（启动日志会打印「C 加速: 已启用」）


## 3.4.0 — 2026-11-20

- **新增极速档位 `fast="turbo"`：约 3 倍速.** 原来 `fast` 只有布尔值，
  内部固定 (klevels=6, passes=2)；现在 `fast` 也接受 `"turbo"`，走 (3, 1)。

  2 vCPU 实测（samples/demo_noisy.wav，20 秒片段）：

  | 档位 | 耗时 | 输出 SI-SDR | 相对提升 |
  |---|---|---|---|
  | `fast=True`（6,2） | 7.6 s | 9.49 dB | +4.47 dB |
  | `fast="turbo"`（3,1） | **2.5 s** | 8.83 dB | +3.81 dB |

  即 **3 倍速度换 0.66 dB**，适合长音频或吞吐优先的场景。默认不变。
- `_speed_params()` 统一解析 fast，`SPEED_PRESETS` 表集中维护档位；
  新增 `test_speed_presets` 与 `test_turbo_produces_valid_output`。

## 3.3.4 — 2026-11-20

- **Fix: 单声道文件整体音量掉 3 dB.** `process_file` 固定用
  `extract_audio(..., channels=2)`，而 ffmpeg 把 mono 上混成 stereo 时按功率守恒
  每个声道衰减 -3 dB，于是**所有单声道素材的处理结果都只有原来一半的幅度**。
  之后 `denoise_fullband` 的 RMS 对齐是相对这个已被削弱的信号做的，补不回来。

  修复：新增 `probe_channels(src)` 探测源声道，按源声道数提取；单声道走
  `channels=1`，最后仍由 `write_wav_stereo` 复制成立体声（复制不衰减）。

  实测（16 kHz 单声道，48 kHz 处理）：修复前输出 -30.80 dB（输入 -27.30），
  修复后 -27.80 dB，差值从 -3.50 dB 收敛到 -0.50 dB（仅剩 mp3 编码损失）。

- 新增回归测试 `test_process_file_mono_level_preserved`：断言处理前后电平差 < 1 dB。

## 3.3.3 — 2026-11-20

- **Fix: 单声道文件静默忽略 `fast`，速度差 2.3 倍.** `engine.process_file` 在
  「左右声道相同」的分支里调用 `denoise_array` 时漏传 `fast=fast`，另一条
  （左右声道不同）分支是传了的。后果是单声道/双声道相同的文件永远跑完整多统计，
  `fast=True` 形同虚设。

  2 核实测（20 秒语音）：修复前 64.7 s（RTF 3.24）、修复后 27 s（RTF 1.35）；
  60 秒音频 87 s → 68 s。立体声互不相同的文件一直正常，所以这个 bug 只在
  单声道素材上暴露——GUI 里处理手机录音、播客单声道导出时都会中招。

- 顺带记录一个反直觉的实测结论：`fast=True` 不仅快 2.2 倍，SNR 也更高
  （16 kHz 真人声 + 粉噪，30 s：fast 33.2 dB vs 非 fast 27.1 dB）。
  快模式不是「降质换速度」，默认就该开。

- 新增回归测试 `test_process_file_propagates_fast`：monkeypatch 掉
  `denoise_array`，断言 `fast` 确实透传到那一层。

## 3.3.2 — 2026-10-31

- **Fix: 人声提取在 VAD 漏检的低电平语音尾巴上打洞.** `p232_266` 的 SI-SDR 从
  14.7 掉到 8.5（原 30 对均值被拖低 0.2 dB）。新增“谐波保护”：帧能量在句子
  电平 30 dB 以内且谐波度 > 0.22 时，人声门不低于 `between`（0.9）；
  纯 BGM 仍由 `music_guard` 整段落地板。
- 原 30 对协议：speech SI-SDR 13.52 → **13.72**（`p232_266` 8.47 → 14.50）；
  白噪 −42.7 dB、纯音乐 −32.0 dB 不变。
- 42 对固定步长：13.93 / 2.337 / 0.9207。
- 文档补上“原 30 对协议”对照：当前默认（频率优先 profile）13.51 / 2.456 /
  0.9118；关闭 profile（v2.8 行为）13.92 / 2.499 / 0.9082——与 v2.7 文档一致。

## 3.3.1 — 2026-10-30

- **Fix: 48 kHz 人声提取崩溃**（`operands could not be broadcast together with
  shapes (780327,) (780326,)`）。48k→16k→48k 的重采样取整会让输出少 1 个样本，
  而 speech 分支提前 return，绕过了分块的长度对齐。
  `voice_sep.separate` 现在严格保持输入长度，`engine._process_chunk` 再兜底一次；
  新增 48k 长度回归测试。
- 3.3.0 的 48k 视频/音频在“人声提取”模式下会直接报错，请用 3.3.1。

## 3.3.0 — 2026-10-30

- **人声特征提取与分离（新“人声提取”模式）.** `GUI/voice_sep.py`，纯 numpy：
  倒谱候选 + Viterbi 基频（70–360 Hz）、时变谐波梳、LPC-16 共振峰、
  2–8 Hz 音节调制、浊音核心分段、整段音乐守卫。
  分离写成 `G = G_npss × G_voice`：不再只问“结构稳不稳”，
  而是问“这一格像不像人在说话”。
- VoiceBank-DEMAND 42 对（固定步长抽样）：SI-SDR **13.94**（v2.7 多统计
  13.67 / voice 13.69），PESQ 2.345（2.351 / 2.330），STOI 0.9203
  （0.9226 / 0.9235）。
- 非人声抑制（8 s 合成素材）：纯音乐 **−32.0 dB**（音乐守卫：有音高无音节 →
  整段落地板），白噪 −42.7 dB，traffic −10.4 dB；干净语音单独过一遍
  SI-SDR 22.25 dB / PESQ 3.88。
- GUI 增加“人声提取（只留人声）”与“人声强度”（0–1，默认 0.8）；
  引擎新增 `content_mode="speech"`；日志打印 F0/浊音/语音段/F1/F2。
- 文档 `docs/VOICE_SEPARATION.md`；复现脚本 `scripts/eval_voice_sep.py`。

## 3.2.0 — 2026-10-30

- **Voice tab: timbre extraction and conversion, our own code.** `voice_transform.py`
  analyses a reference voice (cepstral envelope, F0 distribution, formant peaks,
  speech rate, pauses) and converts a source recording to that timbre:
  pitch mapped to the reference median (resample + WSOLA so duration is kept),
  then a smoothed long-term spectral EQ. No model, no training, pure numpy.
  GUI gained a 音色 tab with 参考音色 / 源朗读 / 输出 and 提取特征 / 转换 buttons.
- The TTS feature stays removed.

## 3.1.4 — 2026-10-30

- Removed the TTS entry (button, `open_tts()` and `tts.py`). Voice work is not
  going to be done through the system TTS; the app is back to denoising only.

## 3.1.3 — 2026-10-30

- **New interface.** The single crowded row of controls is gone; the window is
  now split into 文件 / 模式 / 参数 sections with a 4-column parameter grid, small
  fixed-width fields instead of stretched ones, and a larger log area. Title
  block, button row and progress line are separated.

## 3.1.2 — 2026-10-30

- **Multi-process trajectory denoising.** The clip is split into overlapping
  chunks ((span+2r) frames each) that run in a process pool; each worker decodes
  its own chunk, computes flows and writes its raw output, and the parent
  concatenates them in order into the encoder. Worker count is capped by
  resolution because large frames are memory-bandwidth bound.
  Measured: 640x480 120 frames 33.3 s -> 14.0 s (2.4x);
  1080p 60 frames 98.7 s -> 53.5 s (1.8x);
  1440x1920 is capped at 2 workers (~1.1x, bandwidth bound).
- GPU (MPS) was benchmarked but cannot ship: the bundled Python runtime is
  code-signed and refuses to load `libtorch` (Team ID mismatch). Numbers are in
  docs/history for the record.

## 3.1.1 — 2026-10-29

- **Trajectory video denoising is now streaming.** Frames are decoded, flowed
  and accumulated in a ring buffer (2r+1 frames) instead of loading the whole
  clip; output is piped straight into the encoder. Long videos no longer need
  O(n) memory.
- Flow search moved to 1/4 resolution and warping uses flat-index bilinear
  sampling: 1440x1920 drops from ~4 s/frame to ~2.2 s/frame, 1080p is ~1.2 s.
- Automatic noise estimate now runs as a short pre-pass (8 frames).

## 3.1.0 — 2026-10-29

- **Video denoising now accumulates along motion trajectories.** New
  `traj_denoise.py` computes a dense block-matching flow between consecutive
  frames, warps each neighbour along the trajectory onto the current frame, and
  merges with residual weights. Nothing is segmented out: the moving subject is
  accumulated exactly like the static background (this follows the "continuity
  propagates detail" principle).
  Measured on a clip with synthetic noise (sigma=15, 640x480, 9 frames):
  single-frame denoise 33.06 dB -> trajectory accumulation **35.27 dB**
  (+2.2 dB), with no mask halos. Cost: about 0.7 s/frame at 768x512.
- `engine.process_video_av` defaults to the trajectory path and falls back to
  per-frame denoising if it fails; `--fast` halves the radius.
- Fixed: the GUI video branch still passed the removed `spins` argument.

## 3.0.6 — 2026-10-29

- **Adaptive frame count for the video-to-still merge.** More frames are not
  always better: on handheld footage with a moving subject the registration
  error grows faster than the 1/sqrt(N) noise gain. The merge now measures the
  inter-frame motion and picks 16/12/8/4/3 frames (static -> many, moving ->
  few), overridable with `--still-frames`.
  Same clip: fixed 12 frames 34.14 dB, adaptive 4 frames **34.65 dB**,
  fixed 30 frames 33.04 dB.

## 3.0.5 — 2026-10-29

- **Video to still (multi-frame merge).** New `still_merge.py` and
  `--still SECONDS`: decode 12 consecutive frames, register them with a
  tile-based affine fit, merge with residual weights, and blend back to the
  single-frame result wherever the frames disagree (moving subjects), then
  write one image.
  Measured on a clip with synthetic noise (sigma=15): single-frame denoise
  31.53 dB -> merged still **34.14 dB** (+2.6 dB), SSIM 0.893 -> 0.952.
- GUI: selecting "图片 PNG" with a video input now runs the merge instead of
  failing, so the app can turn a clip into one clean photo.

## 3.0.4 — 2026-10-29

- **Automatic phase density for video.** The pipeline now estimates the frame
  count, resolution and a 10-minute budget, then picks the sliding density:
  short clips get all 64 offsets (no seams), long ones step down to 32/16/8/4.
  A 6 s 1440x1920 clip picks 64; a 60 s 1080p clip picks 16; a 5 min 1080p
  clip picks 4. The choice is logged before processing.
- `--fast` still forces 16, `--quality` forces full sliding plus multi-scale
  fusion.

## 3.0.3 — 2026-10-29

- **Full sliding, no fixed block grid.** The default image path now slides the
  8x8 window over *every* integer offset (64 phases) instead of 16, which
  removes the residual block boundaries: the boundary/interior contrast ratio
  drops from 1.29/1.17 to 1.03/0.94 (1.0 = no seam), PSNR 32.29 -> 32.63 dB.
- `--fast` keeps the 16-phase version; `--quality` fuses 4/8/16 with full
  sliding (32.69 dB, ~3x slower).
- Video keeps 16 phases by default (64 phases per frame is too slow for long
  clips); `--quality` enables full sliding plus multi-scale fusion.

## 3.0.2 — 2026-10-29

- **Arbitrary block partitions.** The image filter no longer assumes a fixed
  8x8 grid: `denoise(..., blocks=(4, 8, 16))` fuses several block sizes, each
  one sliding over its own sub-pixel offsets (a 4x4 grid uses all 16 offsets).
  The outputs are averaged, which costs 2-3x time and buys +0.13 to +0.30 dB.
  Measured (same noise, same metrics):
  kodim23 sigma=25 32.29 -> 32.58 dB, kodim01 25.95 -> 26.25 dB,
  sigma=50 28.43 -> 28.56 and 22.95 -> 23.22 dB.
- `--blocks 4,8,16` on the image CLI; the video CLI gained `--quality`
  (4/8/16 fusion) while `--fast` keeps the single 8x8 partition.
- Still local (no non-local grouping), still ~1 dB behind BM3D, still ~20x
  faster than it.

## 3.0.1 — 2026-10-29

- **Image/video speed-up.** The 2-D DCT is now one 64x64 Kronecker matrix
  instead of two einsum contractions (4.7x on the transform), the BLAS thread
  count is pinned to 1 (Accelerate's small-batch threading was pure overhead:
  2.2x end-to-end), and video frames are filtered in parallel fork workers
  (up to 6x on the frame stage with 8 workers).
  End-to-end on the 768x512 / 24-frame test clip: 18.6 s -> 7.4 s.
- Output is bit-identical to 3.0.0 (same PSNR/SSIM); `npss_image.denoise`
  exposes the same signature.

## 3.0.0 — 2026-10-29

- **Image denoising is now part of the app.** `GUI/npss_image.py`: 8x8 block
  DCT, 3-sigma hard threshold (DC protected), 16-phase cycle-spinning.
  Picker accepts PNG/JPG/JPEG/BMP/TIF/TIFF/WebP/PPM/PGM/JP2; new "图片 PNG"
  mode in the GUI.
  Benchmarks (5 Kodak images, grayscale, AWGN): 27.90 dB / SSIM 0.7785 at
  sigma=25 and 24.08 dB / 0.6392 at sigma=50, i.e. +2.2 / +1.4 dB over a
  Gaussian blur and +3.2 / +3.4 dB over a 3x3 median.
- **Video mode denoises the picture too.** New `GUI/av_denoise.py` decodes the
  frames through ffmpeg, filters each frame with NPSS-Image, denoises the
  soundtrack with the existing NPSS audio path, and re-muxes H.264/AAC.
  The GUI has a "视频画面也降噪" checkbox (on by default); turning it off
  reproduces the old audio-replacement behaviour.
  Test clip (768x512, 12 fps): frame PSNR 27.18 -> 30.53 dB, audio SNR
  6.83 -> 9.51 dB.
- `engine.process_video_av()` is the programmatic entry point for the
  combined video pipeline.
- The GUI keeps every previous audio option unchanged.

## 2.9.2 — 2026-10-28

- Broad media-format support: 20+ audio input extensions and 20+ video
  input extensions through the bundled ffmpeg.
- Audio output codecs follow the output extension: WAV/FLAC/MP3/M4A/AAC/
  OGG/Opus/AIFF/WMA/MKA/AC3/EAC3/MP2/CAF/AU.
- Video output: MP4/M4V/MOV/MKV/AVI/WEBM/FLV/TS/M2TS/MPG/MPEG/3GP/3G2/OGV/
  WMV/ASF; stream-copy when compatible, otherwise codec-matched re-encode
  (H.264/AAC, VP9/Opus, MPEG-4/MP3, MPEG-2/MP2, Theora/Vorbis, WMV2/WMA).
- GUI file dialogs list all supported input/output types.
- CLI now accepts any input container and selects output codec by extension.
- No algorithm change: default profile and quality numbers stay v2.9.1.

## 2.9.1 — 2026-10-26

- New GUI/CLI profile **均衡（频率+结构）** / `blend`: `0.5*(freq + struct)`.
  p232 20: 13.82/2.491/0.9418; p257 30: 14.23/2.444/0.9402.
  It keeps most of freq's PESQ/STOI and recovers part of struct's SI-SDR.
- STOI band-envelope guard tested: +0.0004/+0.0009 STOI but PESQ -0.01 and
  SI down; not enabled by default.
- Default remains **频率优先 (freq)**; all profiles are optional.
- Target mode still development-only; GUI has no target controls.

## 2.9.0 — 2026-10-26

- v2.9 default **frequency quality profile**: soft four-view modulation
  `G ** (1 + 0.5*(0.5 - I_freq))`, selected because frequency raised
  PESQ/STOI on both p232 and p257 in the concrete VoiceBank tune.
- Profiles: `freq` (default), `energy`, `struct`, `off` (v2.8 bit-for-bit).
- Trade-off: p232 13.71/2.499/0.9435 vs base 13.81/2.471/0.9396;
  p257 14.06/2.448/0.9424 vs base 14.29/2.431/0.9372. PESQ/STOI up, SI down.
- No hard target and no target controls in the GUI; target remains a
  development diagnostic only.
- GUI **四视角 profile** dropdown (freq default / energy / struct / off);
  engine and CLI thread the chosen profile to `multi_stat.denoise_best`.
- Evidence: `four_view_tune.csv`, `four_view_tune_p257.csv`.

## 2.8.4 — 2026-10-26

- VoiceBank-DEMAND testset (824 pairs) downloaded, resampled to 16 kHz, and
  used for a concrete four-view ablation/tuning (`scripts/tune_four_views.py`).
- p232 (20) vs p257 (30) results show no single fixed view wins everywhere:
  structure is the consistent SI view; frequency raises PESQ/STOI but lowers
  SI; morphology hurts; all-view fusion is neutral.
- Default v2.7 path unchanged; no hard target added to the GUI.
- Evidence CSV: `four_view_tune.csv`, `four_view_tune_p257.csv`.

## 2.8.3 — 2026-10-26

- Removed all target controls from the GUI (no 15 dB button/spinbox):
  target/gain is a development and evaluation objective, not a user feature.
- GUI stays a plain denoiser; CLI `target_nr.py` / `--target-nr` remain for
  the fixed-effect study.
- Default path unchanged.
- Four-view invariant discovery, gain-target metric and evidence stay in code.

## 2.8.2 — 2026-10-26

- Gain-target evaluation: `--metric si_sdr_gain` / `dsnr` / `snr_out` in
  `GUI/target_nr.py` (requires a clean reference).
- GUI label clarified: **目标噪声底降幅 dB**; 15 dB button is noise-floor,
  not +15 dB SI-SDR/SNR gain.
- Local16 sample target +15 dB SI-SDR: `hit=False`, closest +6.72 dB,
  NR 18.27 dB — reports the miss instead of faking it.
- No change to the blind target path or the default denoiser.

## 2.8.1 — 2026-10-26

- Four-view `discover` now measures invariance across the multi-family
  perturbation bank (white / Student-t / impulsive / AM / bursty / traffic),
  not only white-noise levels.
- GUI: one-click **15 dB** target preset; target spinbox remains 0=off.
- Local16 target 15 check: 8/8 hit, 12.55 SI-SDR / 1.561 PESQ / 0.9153 STOI;
  no regression from the discovery change.
- Protect-map gamma 1.5 and stronger/softer fusions tested: no gain; reverted.
- 15 dB is noise-floor attenuation, not +15 dB SI-SDR / SNR.

## 2.8.0 — 2026-10-26

- 定果寻因 (target mode): fix the noise-floor drop at T dB and solve the dose
  by bisection against the measured drop, instead of fixing thresholds.
- 四视角不变特征 (GUI/four_views.py): energy / frequency / morphology /
  structure protect maps, weights measured per file (stability × AUC).
- `Loads` refactor in multi_stat: gains exposed so re-gating costs one ISTFT
  instead of the full 180-STFT cascade.
- 8-pair evaluation: target 15.00 ± 0.01 dB; SI-SDR +0.31 dB over uniform dose.
- CLI `--target-nr`, GUI spinbox, info dict with hit/miss, dose, evidence.
- No change to the default path: target off reproduces v2.7.0 bit-for-bit.

## 2.7.0 — 2026-10-25

- Energy/SNR weighting: 16k quality 13.92 / 14.03.
- Fast mode: K=6, 2-pass; music 13.62 / voice 13.84; 25 s stereo fast + parallel 9.7 s.
- Long-file (>20 s) chunking fixed (`fast` in args tuple).
- 48k high band ×0.70 soft gain (about −2.15 dB) to reduce hiss.
- Stereo L/R parallel.

## 2.6.1 — 2026-10-24

- High-frequency soft gain: 8k+ ×0.70.
- 8–16k: +1.05 dB → −2.15 dB; 4–8k unchanged.
- Reduces hiss; 16k metrics unchanged.

## 2.6.0 — 2026-10-24

- High/low contribution roles in pivot completion.
- Backbone anchors fill to 1.0; auxiliary fills to 0.82 only with anchor support.
- 16k: music 13.83 / 2.498 / 0.9086; voice 13.96 / 2.484 / 0.9117.
- Hard/soft high-low gating rejected; gate remains continuous.

## 2.5.0 — 2026-10-24

- Pivot completion from time/frequency neighbours (no audio recovery).
- 16k: music 13.81 / 2.497 / 0.9086; voice 13.95 / 2.484 / 0.9117.
- Small but consistent gain over v2.4.
- Time-only completion weaker; time-frequency gaps used.

## 2.4.0 — 2026-10-24

- Soft cross-region topology: 0.5 s regions, 8 bands, adjacent-graph degree.
- 16k: music 13.79 / 2.492 / 0.9085; voice 13.94 / 2.482 / 0.9116.
- Small but consistent gain over v2.3.
- Hard topology and temporal median rejected.

## 2.3.0 — 2026-10-24

- Stereo output: L/R processed independently; identical L/R processed once.
- 48k music low protection (floor 0.70 below 250 Hz).
- 16k unchanged: music 13.77 / voice 13.92.
- 48k 20–250 Hz: −2.52 → −1.05 dB.
- Stereo side energy −0.40 dB; width preserved.
- 8k+ still untouched; true stereo ~2× cost.

## 2.2.0 — 2026-10-23

- 48k full-band path: 16k multi-stat + untouched 8k+ high band.
- Fixes the old 16k-to-48k band-limiting (8–16k was −25 dB).
- 48k 12s test: 8–16k +1.22 dB; RMS matched.
- Output is still mono; 8k+ is not denoised.
- 16k results unchanged: music 13.77 / voice 13.92.

## 2.1.0 — 2026-10-23

- Multi-stat perturbation bank: white, Student-t, impulsive, AM, bursty, traffic.
- Per-family gate + Gmin intersection + 50/50 blend.
- Voice: 40% NMF on the blend.
- Music 13.77 / PESQ 2.487 / STOI 0.9071.
- Voice 13.92 / PESQ 2.480 / STOI 0.9110.
- About 6× single-perturbation cost.
- v2.0 docs archived in `docs/history/v2.0/`.

## 2.0.0 — 2026-10-22

- Best configuration: complementary pivots (5 loops) with `gate_floor=0.30`.
- Music 16k: SI-SDR 13.39, PESQ 2.514, STOI 0.9055.
- Voice 16k: SI-SDR 13.70, PESQ 2.480, STOI 0.9104 (40% NMF blend).
- 48k: legacy NPSS (13.02).
- Added GUI/CLI, parallel chunks, waveform/spectrogram view.
- Added PESQ/STOI evaluation and classical baselines.
- Dual license: academic/non-commercial free; commercial paid.

## 1.x — earlier snapshots

- v1.0: pure algorithm (loops=2, gate_floor=0.1).
- v1.1: added PESQ/STOI.
- v1.2: added classical baselines.
- v1.2 results: music 13.25 / voice 13.65.
