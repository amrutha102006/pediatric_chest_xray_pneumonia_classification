# Securing Clinical Thoracic Triage: A Risk-Adaptive Binary Wire Gate, Scale-Relative Parenchymal Masking, and Multi-Objective Evaluation for Pediatric Chest Radiography

**Author(s):** Pediatric Chest Radiography & Secure Clinical Systems Research Group  
**Target Venue:** IEEE Conference Proceedings (Initial Manuscript Draft)

---

## Abstract

Deep learning triage pipelines for pediatric pneumonia are frequently deployed across heterogeneous clinical networks, where two distinct failure modes threaten diagnostic reliability: (i) **transport-layer and insider image tampering** prior to inference, and (ii) **anatomical shortcut learning** driven by background borders, hospital markers, and collimation artifacts. To bridge this gap, we present an end-to-end **Computer Networks + Digital Image Processing + Deep Learning (CN–DIP–AI)** architecture combining three tightly coupled layers:

1. **SXTV2 & Risk-Adaptive Admission Control:** A binary length-prefixed wire protocol (`!4sIII`, zero Base64 payload expansion) integrating Ed25519 signatures, AES-256-GCM authenticated encryption, a crash-safe SQLite Write-Ahead Logging (WAL) replay ledger, mandatory 100% `8×8` block-level LSB-HMAC fragile watermarking, and a Two-Stage Hybrid Max-Mean Risk Engine routing packets into four audited repositories (`dip_inbox/`, `enhanced_forensics/`, `manual_review/`, and `quarantine/`).
2. **Adaptive-M1 v2 Scale-Relative Lung Masking:** A deterministic 4-stage morphological refinement and soft-alpha fallback engine operating on U-Net probability maps to suppress extra-pulmonary shortcuts without truncating diffuse pneumonia opacities.
3. **Multi-Backbone & Multi-Objective Clinical Evaluation:** Validated across the sanitized zero-leakage Kermany pediatric cohort (`5,267` radiographs: `3,977` train, `666` validation, `624` test).

Across live system and clinical experiments on Windows 11 (`624` test scans), `SXTV2` reduces wire size by **24.9962%** over legacy JSON/Base64 (`SXTV1`, dropping wire overhead from `+33.51%` to `+0.14%`), achieves **100.0%** detection across cryptographic, replay, and in-enclave pixel attacks (`0.0%` FAR), preserves **DenseNet-121 (`Adaptive-M1 v2`)** diagnostic performance with **0.0000** MCC degradation (`0.9327` Accuracy, `0.8594` MCC, `0.9949` Sensitivity), and blocks `624/624` tampered scans that otherwise degrade specificity and MCC (`0.8594 -> 0.8333`). Furthermore, we report an honest empirical negative result comparing gradient-normalized Frank–Wolfe Multiple-Gradient Descent Algorithm (MGDA) against inverse-frequency Weighted Cross-Entropy (WCE).

**Index Terms—** Authenticated Medical Imaging, Binary Wire Framing, Fragile Watermarking, Risk-Adaptive Access Control, Lung Segmentation, Pediatric Pneumonia, Shortcut Learning, MGDA.

---

## I. Introduction & Contributions

Automated computer-aided triage for pediatric chest radiographs must operate under strict clinical safety constraints ($\text{Sensitivity} \ge 0.99$) while receiving studies from distributed acquisition stations over links ranging from gigabit hospital LANs to bandwidth-constrained rural clinics. Existing medical AI deployments typically isolate network transport (e.g., standard TLS tunnels) from pixel-level integrity and anatomical preprocessing. Consequently, once a packet exits a TLS socket, an insider tamper or corrupted pipeline cache leaves no verifiable pixel provenance before neural inference. Conversely, naively encrypting payloads using text-encoded JSON/Base64 wrappers inflates radiographic bandwidth by ~33.5%, while heuristic adaptive security checks risk creating dangerous bypasses if context trust overrides cryptographic verification.

Simultaneously, on the visual modeling side, convolutional neural networks trained on unmasked letterboxed chest radiographs suffer from demographic and site-specific shortcut learning—exhibiting disproportionate false-positive rates (`36.36%`–`47.27%`) on `NORMAL2-` versus `IM-` cohorts in the Kermany dataset [1]. While static binary lung masking (`Fixed M1`) mitigates external borders, it risks blanking out dense unilateral or whiteout consolidations where segmentation confidence drops below fixed thresholds.

To resolve both system security and visual generalization challenges jointly, this work makes four primary contributions:

1. **Non-Bypassable Two-Stage Security Architecture (`CN_Gate`):** We introduce the binary `SXTV2` framing protocol (`!4sIII`) paired with a persistent SQLite WAL `NonceStore`, mandatory `100%` grid `8×8` LSB-HMAC fragile watermarking (`51.142 dB` PSNR, `0.9949` SSIM), and a Hybrid Max-Mean Risk Engine ($R = 0.6 \max r_i + 0.4 \sum w_i r_i$) enforcing four admission folders (`dip_inbox/`, `enhanced_forensics/`, `manual_review/`, `quarantine/`). Crucially, low context risk ($R_{\text{ctx}} = 0.00$) never bypasses cryptographic or watermark verification.
2. **Scale-Relative Adaptive Parenchymal Refinement (`Adaptive-M1 v2`):** We formulate a deterministic 4-stage DIP pipeline using Exact Euclidean Distance Transforms (`EDT`) and soft-alpha fallback (`FB_0.25`) that lifts DenseNet-121 test MCC from `0.7558` (`Letterbox_Only`) and `0.7772` (`Fixed_M1`) to **`0.8594`** (`93.27%` Accuracy, `99.49%` Sensitivity).
3. **End-to-End Empirical System Benchmarking (Tracks A–J):** Using `666` validation and `624` test radiographs with verified zero patient (`group_id`) leakage, we quantify multi-resolution latency, network profile degradation (`LAN` to `Poor` 2 Mbps), TLS 1.3 vs. `SXTV1` vs. `SXTV2` overhead, 8-configuration component ablations, multi-scale tamper localization (`IoU`, `Dice`), concurrency (`1–50` senders), and downstream AI diagnostic preservation.
4. **Honest Empirical Boundaries:** We explicitly document both fragile LSB invalidation under geometric/lossy JPEG transformations and gradient-norm imbalance under normalized MGDA optimization relative to inverse-frequency WCE.

---

## II. Threat Model, Trust Boundaries & `SXTV2` Binary Protocol

### A. Threat Model & Trust Boundaries

We consider four adversary classes across hospital LAN and remote WAN clinics:
1. **Passive/Active Network Adversary (MitM):** Eavesdrops on chest radiographs or mutates ciphertext/header fields in transit.
2. **Replay Adversary:** Captures valid encrypted/signed frames and re-transmits duplicate nonces across server restarts.
3. **Unauthorized Edge Node / Compromised Key:** Transmits scans from an unregistered `sender_id` or signs with an unrecognized Ed25519 key.
4. **Malicious Insider:** Possesses legitimate transport keys (`AES-GCM` / `Ed25519`) but alters localized pixel pathology (`16×16` to `96×96` lesions, copy-move tissue splicing, or foreign scan substitution) prior to transmission.

We assume the edge watermark secret key is provisioned within an isolated acquisition enclave, while any pixel modification outside that enclave—even if subsequently re-encrypted and re-signed with a valid SHA-256 header—must be detected by the full-grid `8×8` LSB-HMAC check.

### B. `SXTV2` Binary Framing & SQLite WAL Persistence

Unlike legacy JSON+Base64 framing (`SXTV1`), which incurs `~33.5%` wire expansion, `SXTV2` prepends a fixed 16-byte big-endian network-byte-order prefix (`!4sIII`) followed directly by unencoded UTF-8 JSON metadata and raw binary cryptographic fields:

```text
+--------+------------+------------+---------+---------------+-------------------+------------------+
| Magic  | header_len | cipher_len | sig_len | header_bytes  | ciphertext_bytes  | signature_bytes  |
| "SXT2" |  uint32    |   uint32   | uint32  | Compact UTF-8 | Raw AES-256-GCM   | Raw 64-byte      |
|  4 B   |    4 B     |    4 B     |   4 B   | JSON Metadata | Ciphertext + 16B  | Ed25519 Sig      |
+--------+------------+------------+---------+---------------+-------------------+------------------+
|<------------ 16-Byte Fixed Prefix --------->|<--- Raw Binary Payload (Zero Base64 Expansion) ---->|
```

Stream parsing via `StreamFrameDecoder` and `read_frame_from_socket` inspects the 4-byte magic prefix and validates `header_len + cipher_len + sig_len <= max_payload_bytes` (`20 MiB` default) *before* allocating payload buffers, neutralizing oversized-length memory exhaustion attacks while handling arbitrary TCP trickle reads and coalesced frames.

For replay resistance across crashes and restarts, `NonceStore` configures SQLite in **Write-Ahead Logging (`WAL`)** mode with three tables:
- `devices(sender_id PRIMARY KEY, pubkey_hex, status IN {'ACTIVE','PROVISIONAL','REVOKED'}, baseline_rtt_ms, enrolled_at)`
- `used_nonces(nonce_hex PRIMARY KEY, sender_id, packet_ts, recorded_at)` checked atomically inside `BEGIN IMMEDIATE` transactions alongside a `±300 s` clock-skew freshness guard.
- `sender_history(id AUTOINCREMENT, sender_id, event_ts, outcome, risk_score)` tracking sliding-window failure rates (`300 s`) for Stage 1 risk scoring.

---

## III. Two-Stage Hybrid Risk Engine & 4-Tier Admission Control

### A. Non-Bypassable Execution Invariant

To eliminate the vulnerability where low context risk bypasses deep inspection, the **Admission Controller** executes in strict serial order:
1. **Stage 1 (`compute_stage1_context_risk`)** evaluates preliminary pre-decryption context $(r_{\text{dev}}, r_{\text{net}}, r_{\text{ses}}) \in [0, 1]^3$. Crucially, $r_{\text{net}}$ is calibrated to tolerate normal WAN links ($\text{RTT} \le 120\text{ ms}$ and $\le 4\times$ baseline yields $r_{\text{net}} = 0.0$) so remote clinics are not falsely escalated.
2. **Mandatory `SecurityGate` Core** verifies *100% of packets*: (i) sender registry status ($\ne\text{REVOKED}$), (ii) Ed25519 signature over `AAD || ciphertext`, (iii) AES-256-GCM AEAD tag, (iv) SQLite WAL nonce uniqueness & freshness, (v) **100% full-grid `8×8` LSB-HMAC watermark** (`np.ndarray` block tamper map), and (vi) exact pixel `SHA-256`. **Any failure triggers an immediate Hard Override to `CRITICAL -> quarantine/`.**
3. **Stage 2 (`compute_stage2_fused_risk`)** computes post-verification image residual risk $r_{\text{img}}$ from dimension consistency and LSB bit-balance statistics, then fuses $\mathbf{r} = (r_{\text{dev}}, r_{\text{net}}, r_{\text{ses}}, r_{\text{img}})$ using weights $\mathbf{w} = (0.25, 0.20, 0.25, 0.30)$.

### B. Candidate Fusion Modes & 4-Tier Policy Routing

We benchmark three risk fusion formulations against a fixed `baseline`:
- **Additive (Candidate 1):** $R_{\text{add}} = \sum_{i=1}^4 w_i r_i$
- **Multiplicative Saturation Heuristic (Candidate 2):** $R_{\text{mult}} = 1 - \prod_{i=1}^4 (1 - w_i r_i)$ *(explicitly a heuristic compounding preference, not a Bayesian independence claim; bounded above at `0.685` under $\mathbf{w}$).*
- **Hybrid Max-Mean (Candidate 3, Selected):**
  $$R_{\text{hybrid}} = 0.6 \max_i(r_i) + 0.4 \sum_{i=1}^4 w_i r_i$$

Using validation-tuned thresholds $(\tau_1, \tau_2, \tau_3) = (0.25, 0.55, 0.85)$, packets route deterministically:
- **LOW ($R < 0.25$):** Standard check $\rightarrow$ `dip_inbox/` $\rightarrow$ AI inference.
- **MEDIUM ($0.25 \le R < 0.55$):** Routed to `enhanced_forensics/` for secondary LSB histogram cross-audit; clean scans promote to `dip_inbox/` (`ENHANCED_OK`).
- **HIGH ($0.55 \le R < 0.85$):** Held in `manual_review/` with spatial block maps and forensic JSON; **downstream AI blocked**.
- **CRITICAL ($R \ge 0.85$ or Gate Fail):** Blocked to `quarantine/`.

---

## IV. Adaptive DIP (`Adaptive-M1 v2`) & Multi-Objective Optimization

### A. 4-Stage Scale-Relative `Adaptive-M1 v2` Pipeline

Operating on cached TorchXRayVision U-Net right/left probability maps $(P_R, P_L)$ at reference scale $L = \min(H, W) = 512\text{ px}$, `Adaptive-M1 v2` computes per-lung descriptors $(\text{Cov}_k, U_{\text{prob},k}, H_{\text{frac},k}, C_k, D_{\text{sol},k}, A_{\text{sym}})$ and applies Exact EDT morphology with scale-relative radii $r_d = \operatorname{round}(0.012 L) = 6\text{ px}$ and $r_c = \operatorname{round}(0.006 L) = 3\text{ px}$:
- **Rule A (Unreliable Flag):** If $\text{Cov}_k < 0.09$ (or total $< 0.18$) AND $U_{\text{prob},k} > 0.035$, route to soft-alpha fallback `FB_0.25` ($I_{\text{out}} = M \cdot I + 0.25(1 - M) \cdot I$) to preserve diffuse whiteout consolidations without reintroducing bright border shortcuts.
- **Rules B–E:** Prune micro-components ($< \max(4, \operatorname{round}(0.005 A_{\max,k}))$), fill internal holes ($H_{\text{frac}} > 0.01$), apply local EDT closing/dilation on sulcus notches ($D_{\text{sol}} > 0.08$ & $U_{\text{prob}} > 0.02$, keeping `convex_hull=False`), and trim sub-diaphragmatic bleed ($\text{Cov}_{\text{total}} > 0.70$).
- **Stage 3 Self-Verification Gate:** Rejects any candidate repair increasing $C_k$ or $H_{\text{frac},k}$ or violating coverage bounds $[0.10, 0.70]$.

### B. Inverse-Frequency WCE vs. MGDA Multi-Objective Study

Because pediatric triage cohorts exhibit class imbalance (`1,065` NORMAL vs. `2,912` PNEUMONIA in `train`), we compared inverse-frequency WCE ($w_0 = 1.8672, w_1 = 0.6829$) against Weighted Focal Loss ($\gamma=2.0$) and Frank–Wolfe MGDA balancing $\nabla \mathcal{L}_{\text{WCE}}$ and $\nabla \mathcal{L}_{\text{Focal}}$ across ResNet-50, DenseNet-121, and EfficientNet-B0. All models were selected by validation MCC subject to $\text{Sensitivity}_{\text{val}} \ge 0.99$.

---

## V. Comprehensive Experimental Evaluation (Tracks A–J)

All experiments were executed locally on Windows 11 (`AMD64`, 16 logical cores, `23.14 GB` RAM, Python `3.14.7`, SQLite `3.50.4`) using the zero-leakage `corrected_split_manifest.csv` (`3,977` train, `666` val, `624` test).

### A. Dataset & Multi-Resolution Gate Latency (Track A)

| Split / Resolution | Samples ($N$) | NORMAL | PNEUMONIA | Median Size (px) | Mean Gate Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` split | 3,977 | 1,065 | 2,912 | `1296 × 930` | — | — |
| `val` split | 666 | 181 | 485 | `1280 × 896` | — | — |
| `test` split | 624 | 234 | 390 | `1265 × 870` | — | — |
| `256 × 256` | 20 | — | — | `256 × 256` | 28.584 | 34.692 |
| `512 × 512` | 20 | — | — | `512 × 512` | 102.807 | 142.686 |
| `768 × 768` | 20 | — | — | `768 × 768` | 207.284 | 230.141 |
| `1024 × 1024` | 20 | — | — | `1024 × 1024` | 391.235 | 468.253 |
| `Native` | 20 | — | — | Native | 1245.673 | 1964.705 |

### B. Attack Detection & Watermark Sensitivity (Track B & Track C)

Across `n = 40` test scans per category at `512×512` (Track B), `Clean_Baseline` achieved **`0.0%` FAR** (`92.686 ms`), while all cryptographic, replay, and pixel-tampering vectors achieved **`100.0%` Detection Rate (`0.0%` FRR)**:
- **Crypto / Protocol (`1.872–3.851 ms`):** `replay`, `ciphertext_bitflip (1B)`, `header_tamper`, `unknown_sender`, `compromised_signing_key` — `100.0%` blocked.
- **Pixel Tamper (`82.463–90.506 ms`):** `lsb_noise (10%)` (`0.9993` failed blocks), `local_patch 16×16 / 48×48 / 96×96`, `copy_move (48×48)`, `image_replacement (100%)` — `100.0%` blocked.
- **Geometric / Photometric / JPEG Transforms:** `crop (5%/15%)`, `resize (0.75x/1.25x)`, `rotate (2°/10°)`, `brightness (±15%)`, `contrast (+15%)`, and `JPEG (QF=95/75/50)` all invalidated `100.0%` of scans (`mean_failed_block_ratio = 1.0`), confirming the strict fragile boundary expected of LSB-HMAC watermarks.

**Track C Watermark Block-Size Sweep (`n = 50`, `512×512`, `16×16` aligned patch):**

| Block Size | Mean PSNR (dB) | Mean SSIM | Embed (ms) | Verify (ms) | Detection (%) | 16×16 IoU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4×4` | 51.139 | 0.994933 | 250.120 | 305.529 | 100.0 | 1.0000 |
| **`8×8`** | **51.142** | **0.994935** | **62.777** | **77.352** | **100.0** | **1.0000** |
| `16×16` | 51.142 | 0.994937 | 16.252 | 19.762 | 100.0 | 0.2500 |
| `32×32` | 51.140 | 0.994945 | 6.855 | 7.819 | 100.0 | 0.0625 |

`8×8` achieves the optimal accuracy-speed Pareto point (`4×` faster than `4×4` while retaining `1.0000` `16×16` block IoU).

### C. Pixel-Level Tamper Localization (Track H, Random Unaligned Placement, `n = 60`)

| Size Tier | Patch Size | Area (%) | Mean IoU | Mean Dice | Precision | Recall | Boundary Error (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Small (`<1%`) | `16×16` | 0.098% | 0.5389 | 0.6926 | 0.5389 | 1.0000 | 3.431 |
| Small (`<1%`) | `32×32` | 0.391% | 0.6907 | 0.8148 | 0.6907 | 1.0000 | 3.532 |
| Medium (`1%–5%`) | `64×64` | 1.562% | 0.8033 | 0.8905 | 0.8033 | 1.0000 | 3.841 |
| Medium (`1%–5%`) | `96×96` | 3.516% | 0.8686 | 0.9294 | 0.8686 | 1.0000 | 3.603 |
| Large (`>5%`) | `160×160` | 9.766% | 0.9222 | 0.9594 | 0.9222 | 1.0000 | 3.371 |
| Large (`>5%`) | `256×256` | 25.000% | 0.9487 | 0.9736 | 0.9487 | 1.0000 | 3.462 |

### D. Two-Stage Risk Engine Calibration & Policy Routing (Track D, `666` Val $\rightarrow$ `624` Test)

| Mode | `C0` LAN (`dip_inbox`) | `C1` WAN 35ms (`dip_inbox`) | `C2` Prov + Drift (`enhanced` $\to$ `inbox`) | `C3` High Burst (`manual_review`) | `A1` Tamper (`quarantine`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 100.0% (`R=0.0`) | 100.0% (`R=0.0`) | 100.0% LOW (`R=0.0`) | **0.0% held** (100% inbox) | 100.0% |
| `additive` | 100.0% (`R=0.0`) | 100.0% (`R=0.0`) | 100.0% MED (`0.2771`) | **100.0% held** (`0.5500`) | 100.0% |
| `multiplicative` | 100.0% (`R=0.0`) | 100.0% (`R=0.0`) | 100.0% MED (`0.2594`) | **0.0% held** (saturates `0.4600`) | 100.0% |
| **`hybrid` (Selected)** | **100.0%** (`R=0.0`) | **100.0%** (`R=0.0`) | **100.0% MED** (`0.5358`) | **100.0% held** (`0.8200`) | **100.0%** |

Notice `multiplicative` saturation misses `C3_Suspicious_Burst` (`0.4600 < 0.55`), whereas **`hybrid`** cleanly separates all five operational streams on all `624` test radiographs.

### E. Protocol Overhead & Network Emulation (Track E & Track F)

**Track F (`n = 25` `512×512` PNG scans, mean `210,885.1 B`):**

| Wire Protocol | Mean Wire Size (B) | Overhead vs Raw (%) | Reduction vs `SXTV1` | Serialize + TX (ms) | Throughput (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_Raw_PNG` | 210,885.1 | 0.0000% | — | 0.286 | 242.946 |
| `2_PNG_over_TLS13` | 213,377.3 | +1.1818% | 24.2152% | 42.570 | 4.743 |
| `3_Legacy_SXTV1_Base64` | 281,556.7 | +33.5119% | 0.0000% | 3.090 | 84.811 |
| **`4_Proposed_SXTV2_Binary`** | **211,178.1** | **+0.1389%** | **24.9962%** | **2.106** | **91.938** |

**Track E Network Emulation (`n = 12` `512×512` scans per profile):**
- `LAN` (`1000 Mbps`, `1–5 ms`, `0%` loss): `113.41 ms` mean E2E (`138.90 ms` p95), `4.377 scans/s`.
- `WAN` (`100 Mbps`, `27–33 ms`, `0.1%` loss): `144.68 ms` mean (`172.72 ms` p95), `4.141 scans/s`.
- `Constrained` (`10 Mbps`, `90–110 ms`, `1.0%` loss): `490.76 ms` mean (`632.51 ms` p95), `1.690 scans/s`.
- `Poor` (`2 Mbps`, `175–225 ms`, `3.0%` loss): `1933.52 ms` mean (`2355.46 ms` p95), `0.493 scans/s`.

### F. Component Ablation & Concurrency Scalability (Track G & Track J)

**Track G (`n = 20` clean, `n = 80` attack evaluations per row):** Removing `Ed25519` (`sig_det -> 0%`), `NonceStore` (`replay_det -> 0%`), `8×8 Watermark` (`tamper_det -> 0%`, `IoU -> 0.0`), or `SHA-256` each reduces overall attack detection from **`100.0%`** to **`75.0%`**. Removing the Risk Engine or Adaptive Policy drops high-risk context escalation from **`100.0%`** to **`0.0%`**.

**Track J (`256×256` TCP stress test across `1, 5, 10, 25, 50` concurrent senders):** Throughput rises from `23.16 scans/s` (`1` sender, `42.70 ms` mean E2E) to `39.48 scans/s` (`5` senders, `119.65 ms`) and plateaus at **`43.26 scans/s`** (`50` senders, `973.87 ms` mean, `1343.34 ms` p95, `32` peak queue, `0.0%` timeout/failures).

### G. Downstream DenseNet-121 AI Impact & Multi-Backbone / MGDA Results (Track I & Track 3)

**Track I (`DenseNet-121 Adaptive-M1 v2`, `n = 624` held-out test scans, `threshold = 0.50`):**

| Evaluation Stream | Blocked | Served | Accuracy | Sensitivity | Specificity | ROC-AUC | MCC | TP / TN / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_Original_Clean` | 0 | 624 | 0.9327 | 0.9949 | 0.8291 | 0.9875 | 0.8594 | 388 / 194 / 40 / 2 |
| `2_Watermarked_Clean` | 0 | 624 | 0.9327 | 0.9949 | 0.8291 | 0.9872 | 0.8594 | 388 / 194 / 40 / 2 |
| `3_Unblocked_Tampered_48x48` | 0 | 624 | 0.9199 | 0.9949 | 0.7949 | 0.9855 | 0.8333 | 388 / 186 / 48 / 2 |
| `4_Gate_Blocked_Tampered` | **624** | **0** | — | — | — | — | — | 0 / 0 / 0 / 0 |

**Multi-Backbone Masking & MGDA Ablation (`n = 624` test scans):**
- **ResNet-50:** `Letterbox_Only` (`0.6720` MCC) $\rightarrow$ `Fixed_M1` (`0.7826` MCC) $\rightarrow$ `Adaptive_M1_v2` (**`0.8366` MCC**, `NORMAL2-` FPR drops `47.27% -> 24.85%`).
- **DenseNet-121:** `Letterbox_Only` (`0.7558` MCC) $\rightarrow$ `Fixed_M1` (`0.7772` MCC) $\rightarrow$ `Adaptive_M1_v2` (**`0.8594` MCC**, `NORMAL2-` FPR drops `36.36% -> 20.61%`).
- **Normalized MGDA Negative Result:** Across all three architectures, Frank–Wolfe MGDA balancing WCE and Focal objectives lowered calibrated specificity due to gradient-norm dominance: ResNet-50 `0.7397` (`-0.0969` vs WCE), DenseNet-121 `0.6767` (`-0.1827`), and EfficientNet-B0 `0.6623` (`-0.0946`).

---

## VI. Discussion, Limitations & Future Work

1. **Fragile Watermark Sensitivity:** As confirmed in Track B, lossless transport (`PNG` inside `SXTV2`) yields `0.0%` FAR, whereas lossy `JPEG` (`QF=95/75/50`) or geometric edits (`crop`, `resize`, `rotate`) alter LSBs and trigger `100%` invalidation. In DICOM/PNG clinical PACS workflows, lossless framing is an asset—converting silent recompression into an explicit tamper signal. Semi-fragile DWT/DCT watermarking remains future work for lossy teleradiology links.
2. **Adversarial Scope Boundary:** Cryptographic + fragile watermarking blocks unauthorized manipulation in transit and outside the acquisition enclave, but does not protect against clean-label poisoning before enclave signing or gradient-based adversarial perturbations crafted prior to acquisition.
3. **Throughput Plateau & Scalability:** Track J (`~43 scans/s`) reflects Python GIL + synchronous CPU hashing across 16 cores; horizontally sharding the stateless verification stage via multiprocessing workers would scale near-linearly with cores.
4. **MGDA Negative Result:** Reporting that inverse-frequency WCE (`0.8594` MCC) consistently outperformed normalized MGDA (`0.6767` MCC) reinforces the importance of empirical ablation over assuming Pareto gradient solvers universally beat domain-calibrated class weighting.

---

## References

[1] D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, Feb. 2018.  
[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc. MICCAI*, 2015, pp. 234–241.  
[3] G. Huang, Z. Liu, L. Van Der Maaten, and K. Q. Weinberger, "Densely connected convolutional networks," in *Proc. IEEE CVPR*, 2017, pp. 4700–4708.  
[4] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, Academic Press, 1994, pp. 474–485.  
[5] J.-A. Désidéri, "Multiple-gradient descent algorithm (MGDA) for multiobjective optimization," *C. R. Math.*, vol. 350, nos. 5–6, pp. 313–318, Mar. 2012.  
[6] M. Dworkin, "Recommendation for block cipher modes of operation: Galois/Counter Mode (GCM) and GMAC," NIST SP 800-38D, Nov. 2007.  
[7] D. J. Bernstein et al., "High-speed high-security signatures," *J. Cryptographic Engineering*, vol. 2, no. 2, pp. 77–89, Sep. 2012.
