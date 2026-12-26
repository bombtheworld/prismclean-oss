# PrismClean · 语音训练数据质检门与无损自动修剪器

<p align="center">
  <a href="./README.md">English</a> · <strong>简体中文</strong> · <a href="https://bombtheworld.github.io/prismclean-oss/">在线交互展示页</a> · <a href="./ARCHITECTURE.md">架构与路线图</a> · <a href="./benchmarks/phase3_ablation/README.md">Phase 3 评测详情</a>
</p>

> **别再把 GPU 训练算力浪费在脏音频切片上了。**  
> 专为 TTS、语音克隆与歌声转换（SVC）打造的训练前数据质检门、采样级可逆自动修剪器与本地 A/B 试听审计台。

**PrismClean** 是一个极轻依赖（核心仅需纯 Python + `numpy`）的语音训练数据预处理工具链，内置可解释声学异常检测模型 **`PrismCleanNet`**、可选声纹/音色一致性过滤、带安全留白的无损头尾修剪、零外部依赖的本地 **`prismclean studio`** 试听台，以及经过上游真实代码验证的 **Seed-VC / RVC / F5-TTS** 导出器。

> **明确产品定位**：PrismClean **不是** UVR5 或 Demucs 那类完整伴奏分离工具。如果原始素材带有完整伴奏，请先做人声分离，再在正式训练前用 PrismClean 拦截残余和声/混响、爆音、低频轰鸣、宽带底噪、串人声切片和脏头尾。

---

## 为什么需要 PrismClean？

微调 Seed-VC、RVC、F5-TTS 等语音/歌声模型翻车，很多时候不是底座模型弱，而是训练切片里暗藏了：
- **0 dBFS 硬削波爆音**与剧烈波动的响度差异；
- **宽立体声和声 / 伴奏残余 / 混响渗透**伪装成干人声；
- **带底噪、喷麦呼吸或长静音的切片头尾**（例如 5 秒切片里只有 2.0–4.3 秒是干净人声）；
- **低中频伴奏轰鸣**或混入的**其他说话人 / 串通道片段**；
- **框架数据格式暗坑**（例如 RVC 训练集目录混入隐藏文件报错、F5-TTS `metadata.csv` 引号转义异常或时长越界）。

PrismClean 会自动扫描音频目录，通过自监督鲁棒掩码去噪自编码器（**`PrismCleanNet`**）学习数据集的干净声学流形，用可读原因隔离脏切片，**无损**修剪噪头噪尾（默认保留 `60 ms` 安全缓冲边防止吞掉弱辅音和字尾，并记录精确整数采样点偏移以支持原位回滚），再通过 **`prismclean studio`** 人工 A/B 复核，最后一键导出可直接送入上游训练框架的标准数据集。

## 核心工程原则
1. **无损且采样级可逆**：绝不覆盖原始音频。每条切片在 `manifest.json` 中完整记录整数采样点偏移（`raw_start_samp`、`raw_end_samp`、`trim_head_samp`、`trim_tail_samp`、`trimmed_start_samp`、`trimmed_end_samp`、`sample_rate`）、`source_sha256` 与 `trim_pad_sec`（默认 `60 ms`）。
2. **透明可配置，拒绝玄学打分**：所有声学特征公式、硬阈值红线、声纹过滤 DSP 参数与已知局限均写入 `manifest.json`，并支持通过 CLI 参数自由覆写。
3. **零重型核心依赖**：核心质检、切片、STFT 居中人声提取、`PrismCleanNet`、纯 NumPy MFCC 音色一致性过滤、三大导出器与本地 Studio 仅需 Python + `numpy`（纯 `.wav` 输入在 macOS/Linux/Windows 上零外部二进制依赖；`.mp3`/`.m4a`/`.flac` 等压缩格式自动调用 macOS 原生 `afconvert` 或系统 `PATH` 中的 `ffmpeg`）。

---

## 30 秒快速上手

```bash
git clone https://github.com/bombtheworld/prismclean-oss.git
cd prismclean-oss
pip install -e .

# 1. 清洗单人声训练目录（强烈推荐开启 --speaker-filter！）
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter

# 2. 启动本地可视化审计台，对比清洗前后波形并手工覆写保留/隔离决策
#    传入 --source-root 显式授权读取原始目录，用于 Before/After 试听对比
prismclean studio ./outputs/run_01 --source-root ./raw_audio

# 3. 导出经过上游真实代码验证的标准数据集（自动生效 review_overrides.json 人工复核结果）
prismclean export ./outputs/run_01 --format seed-vc --sr 44100 --out ./exports/seed_vc
prismclean export ./outputs/run_01 --format rvc     --sr 40000 --out ./exports/rvc
prismclean export ./outputs/run_01 --format f5-tts  --transcripts ./tx.json --out ./exports/f5_tts
```

### 声纹 / 音色一致性过滤（单人声数据集强烈推荐）

```bash
# 内置零依赖纯 NumPy MFCC 音色/通道一致性代理（无需安装 PyTorch）
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter

# 提供一条可信目标人声参考片段（当目录中脏/串人声比例可能超过 50% 时推荐）
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-filter --speaker-ref ./target_ref.wav

# 可选神经网络声纹后端（需用户自行安装依赖；缺包立即明确报错，绝不静默降级）
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-backend resemblyzer
prismclean clean ./raw_audio --out ./outputs/run_01 --speaker-backend speechbrain --speaker-model-dir ./ecapa_local
```

> **诚实局限说明**：内置 `mfcc` 后端是**纯 NumPy 声学音色与通道一致性代理**，并非深度神经网络声纹验证模型。同一说话人若更换麦克风/EQ/混响环境，MFCC 相似度可能下降；两个音色相近的不同说话人也可能通过阈值。未指定 `--speaker-ref` 时，质心估计假设目标说话人在声学干净切片中占严格多数（`>50%`）。

---

## 经真实上游加载器验证的导出器（3/3 全通）

每个导出器都严格校验重采样后的磁盘 WAV（头信息、精确帧数、非静音），采用原子暂存与事务回滚机制，并生成可审计的 `export_receipt.json`。三家导出器均已在 Colab Pro L4（`Python 3.13.18`，`PyTorch 2.14.1+cu130`）上**直接喂入真实官方仓库验证通过**（详见 [upstream_verification_report.json](./benchmarks/phase3_ablation/results/upstream_verification_report.json)）：

| 格式 | 上游官方仓库与验证 Commit | 真实运行的加载器 | 导出规范 | 实测结果 |
| :--- | :--- | :--- | :--- | :--- |
| `seed-vc` | `Plachtaa/seed-vc` @ `51383efd` | `data/ft_dataset.py`（`FT_Dataset`，禁用静默随机重试）+ 400 步微调训练 | `<out>/dataset/*.wav`，PCM16 单声道 @ `22050`/`44100` Hz，闭区间 `1.0–30.0 s` | **19/19 通过**（`rc=0`）+ 完整微调与推理跑通 |
| `rvc` | `RVC-Project/Retrieval-based-Voice-Conversion-WebUI` @ `81eed5e8` | `python -m train.preprocess`（逐条校验 `0..N-1` 在 `0_gt_wavs/` 与 `1_16k_wavs/` 全覆盖） | 严格扁平 `<out>/trainset/*.wav`（纯 ASCII 安全文件名，零隐藏文件/非 WAV），PCM16 单声道 @ `32000`/`40000`/`48000` Hz | **19/19 通过**（34 对切片完全对齐，0 报错，`rc=0`） |
| `f5-tts` | `SWivid/F5-TTS` @ `aed054c8` | `src/f5_tts/train/datasets/prepare_csv_wavs.py` | `<out>/wavs/*.wav`（PCM16 单声道 @ `24000` Hz，默认 `0.4–30.0 s`）+ UTF-8 `metadata.csv`（`audio_file\|text`，绝对 POSIX 路径） | **19/19 通过**（`raw.arrow`、`duration.json`、`vocab.txt` 全齐，`rc=0`） |

- **严禁伪造文本**：`--format f5-tts` 拒绝生成占位/虚假文本，必须提供真实切片级转录（`--transcripts <.json|.tsv|.csv>`），或通过 `--emit-template` 生成明确不可训练的填写模板。移动导出目录后，可用 `prismclean export --format f5-tts --relocate <dir>` 一键重写绝对路径。
- **反相立体声放行保护**：被隔离的立体声切片保留原双声道便于 Studio 排查。若人工把立体声隔离切片改判为 `keep`，导出器默认拒绝会引发相位抵消的混音（`--promoted-stereo refuse_unsafe`），需显式指定 `left` 或 `right` 声道。

---

## Phase 3 公开数据集实测结果（LibriTTS-R，CC BY 4.0）

完整可复现脚本与原始 JSON 报告位于 [benchmarks/phase3_ablation/](./benchmarks/phase3_ablation/)（基于 **LibriTTS-R `dev-clean`**，严格章节不重叠、说话人不重叠、等规模对比，且**全程使用 PrismClean 默认阈值，零针对性调参**）。

### Tier 1 — 数据质检与可逆自动修剪审计（`N = 36`：20 条干净/脏边 + 12 条声学缺陷 + 4 条真实串人声）

| 实验组 | 声学缺陷召回 | 串人声召回 | 综合 F1 | 干净误杀率 | 脏边保留（完整/切分/丢弃） | 注入脏边清除率 | 响度标准差（前→后） | 爆音率（前→后） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prismclean_core`（纯 DSP，未开声纹） | 75.0% (9/12) | 25.0% (1/4) | **0.741** | 5.0% (1/20) | 9 / 0 / 1 | **99.4%** | `4.501 → 0.025 dB` | `3.15% → 0.000%` |
| `prismclean_mfcc`（零依赖 `--speaker-filter`） | **100.0%** (12/12) | **75.0%** (3/4) | **0.938** | 5.0% (1/20) | 9 / 0 / 1 | **99.4%** | `4.501 → 0.028 dB` | `3.15% → 0.000%` |
| `prismclean_resemblyzer`（`--speaker-backend resemblyzer`） | **100.0%** (12/12) | **100.0%** (4/4) | **0.970** | 5.0% (1/20) | 9 / 0 / 1 | **99.4%** | `4.501 → 0.001 dB` | `3.15% → 0.000%` |

- **修剪边界实测**：在 10 条带脏头尾的干净音频中，9/10 保持完整单段（0 误切），清除 **99.39%** 注入脏边，向原音频头部平均仅侵蚀 **1.44 ms**（尾部 137.2 ms，主要为原句自带尾静音，下游 Whisper 中位 WER 保持 `0.00%`）。
- **关键发现**：`prismclean_core` 100% 拦住了硬爆音（3/3）、低中频轰鸣（3/3）和宽立体声渗透（3/3），但漏掉了 3/3 平稳宽带白/粉噪（5 dB SNR）以及未开声纹过滤时的 3/4 串人声。仅开启零依赖的 `--speaker-filter`（纯 NumPy MFCC），声学缺陷召回立刻从 **75.0% 跃升至 100.0%**，综合 F1 从 **0.741 跃升至 0.938** 且误杀率不增；开启 `resemblyzer` 则实现 **16/16 零漏放（F1 = 0.970）**。

### Tier 2 — 下游 Seed-VC 微调消融（L4 GPU，400 步，独立 ECAPA-TDNN 与 Whisper `small.en` 评测）

| 实验组 | 实际训练集构成 | 音色相似度 (ECAPA SECS ↑) | 相对 Dirty 变化 (95% 句级 CI*) | Whisper WER ↓ | 输出爆音率 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `zero_shot` | 0（未微调基座） | `0.7577 ± 0.0400` | `-0.0548 [-0.0645, -0.0447]` | `2.90%` | `0.0015%` |
| `dirty_raw` | 36（20 净 + 16 脏） | `0.8126 ± 0.0338` | 基准 | `2.13%` | `0.0014%` |
| `prismclean_core` | 25（19 净 + 3 底噪 + 3 串人声） | `0.7917 ± 0.0375` | `-0.0209 [-0.0298, -0.0115]` | `4.02%` | `0.0002%` |
| `prismclean_resemblyzer` | **19（19 净 + 0 脏）** | **`0.8146 ± 0.0312`** | `+0.0020 [-0.0076, +0.0123]` | `2.36%`（中位 `0.00%`） | **`0.0000%`** |
| `oracle_perfect_gate` | 20（理论完美清洗子集） | `0.8225 ± 0.0322` | `+0.0100 [+0.0030, +0.0177]` | `2.61%` | `0.0002%` |
| `oracle_full_clean` | 36（全量纯净天花板） | `0.8276 ± 0.0260` | `+0.0151 [+0.0069, +0.0226]` | `2.99%` | `0.0002%` |

*诚实的实验解读与边界说明*：
1. **为什么纯 DSP（`prismclean_core`）反降分（`-0.0209` SECS、WER `4.02%`）**：它在未开声纹过滤时切掉了 9 条目标说话人的损伤切片，却放行了 3 条宽带底噪和 3 条串人声，反而将脏数据在剩余 25 条中的占比浓缩到了 24%。**实践建议：单人声数据集务必开启 `--speaker-filter`（零依赖 MFCC）或 `--speaker-backend resemblyzer`。**
2. **为什么纯净组相对 `dirty_raw` 的 SECS 增幅温和**：Seed-VC 预训练底座本身零样本已有 `0.7577`，且这组基准中 `dirty_raw` 仍有 29/36 条含目标人声，连理论完美的 20 条 `oracle_perfect_gate` 增幅也仅为 `+0.0100`。`prismclean_resemblyzer` 达成了 100% 脏数据拦截、**0.0000% 输出爆音**、`0.00%` 中位 WER 以及正向 `+0.0020` SECS（单权重置信区间跨零）。
3. `*` 置信区间反映单次训练权重与单次扩散采样下 16 条测试句的句级采样不确定度，不包含跨随机种子训练方差。针对重度污染歌声数据集（OpenSinger / GTSinger）与 RVC 的多种子对比实验规划在 v1.1 / v2.0 开展。

---

## 本地可视化审计台（`prismclean studio`）
- 严格仅绑定本机回环地址（`127.0.0.1`），内置 Host/Origin 校验、CSRF 令牌、路径越狱与软链拦截、显式 `--source-root` 原始音频授权及防 XSS 渲染。
- **Before / After 无损试听**：支持 RFC 9110 `206 Partial Content` 拖动播放，并基于分析时间轴（`[raw_start_samp, raw_end_samp)`）精确切出原始切片供对照，自动检测源文件 `source_sha256` 是否变更。
- **非破坏性人工复核**：保留/隔离/重置决策原子写入绑定 `manifest_sha256` 的 `review_overrides.json`，支持跨进程文件锁与乐观版本号并发保护。

## 路线图
详见 [ARCHITECTURE.md](./ARCHITECTURE.md)：
- **Phase 1（已完成）**：无损核心质量门（`PrismCleanNet`、采样级可逆修剪、`60 ms` 安全缓冲边）。
- **Phase 2（已完成）**：可插拔声纹/音色一致性过滤、三大导出器（`seed-vc` / `rvc` / `f5-tts`）与零依赖 `prismclean studio`。
- **Phase 3（已完成）**：LibriTTS-R 公开数据集消融实测 + Colab Pro L4 三大上游加载器真实运行验证。
- **Phase 4（v1.0 → v1.1 → v2.0）**：双语 `v1.0.0` 发布与交互式展示页（`docs/index.html`）→ **`v1.1.0`（已完成）**：将核心 `spectral_flatness` 升级为 `400–4000 Hz` 活动帧中位平坦度，彻底修复 Phase 3 暴露的带限宽带底噪漏检盲区 → 下一步：OpenSinger/RVC 歌声重污染评测与 v2.0 开源轻量帧级神经质检模型 `PrismClean-FrameGuard`（3M–8M 参数）。

## 开源协议与致谢
- PrismClean 代码基于 **MIT License** 开源（[LICENSE](./LICENSE)）。
- Phase 3 基准数据使用公开协议 **LibriTTS-R**（CC BY 4.0，Koizumi et al., Interspeech 2023）；本仓库不包含任何受版权保护的音频或大型二进制权重。
