# Decoding Serial from Audio

The sync box sends each video frame's ID as serial data on one audio channel (`serial_channel` in `scripts/sites.py`). This page explains how `scripts/decode/wavfileparser.py` reads it.

## The signal

- 9600 baud, 8N1 (one start bit, 8 data bits, one stop bit), line idles high.
- 5 bytes per video frame, about 29.5 frames per second.
- Each byte carries 7 bits of the frame ID in its low 7 bits. Byte 1 holds the lowest 7 bits. Bits arrive LSB first.
- At 44.1 kHz one bit lasts 44100 / 9600 = 4.59 samples, and one byte about 46 samples. In the recordings, consecutive start bits are 46 to 48 samples apart.
- Between frames the line stays high for about 1270 samples.

## How the decoder reads it (`decode_uart`)

1. Normalize the channel to [0, 1] and threshold at 0.5. If most samples are low, invert (the line idles high).
2. A frame starts at the first falling edge after at least 100 bit times (459 samples) of high.
3. For each byte, find the start bit's falling edge. Read data bits 0 to 6 at their centres: 1.5, 2.5, ..., 7.5 bit times after the edge. Check that the stop bit, 9.5 bit times after the edge, is high.
4. The next byte's start bit is the first falling edge within 4 bit times after the stop bit's centre.
5. The frame ID is byte1 + byte2·2^7 + byte3·2^14 + byte4·2^21 + byte5·2^28.
6. Drop a frame if a byte is missing or a stop bit reads low.

Each CSV row's `start_sample` is the first start bit's falling edge. `end_sample` is the end of the last stop bit (exclusive). Every site uses the same decoder, so the site presets no longer change the decode.

## Why we replaced the fixed-offset decoder

The old decoder (`decode_by_block`, described below) finds the last low sample of each frame and reads all 35 bits at fixed offsets counted back from it. Its offsets assume byte starts 47 samples apart, but in the recordings they are 46 to 48 apart. So the further a bit is from the end of the frame, the further its tap drifts. Byte 1 bit 0 is furthest from the end.

Bit 0 of byte 1 covers samples 4.1 to 8.7 after the frame's first falling edge. The old decoder's tap for it lands at sample 5 in the lounge and clinic, which is the very start of the bit. In the sleep room it lands at sample 4, before the bit starts. That's because sleep-room frames are 1 sample shorter: from first start bit to last low sample they are usually 226 samples long, against 227 elsewhere.

We ran both decoders on 60 s from the middle of 3 or 4 recordings per room, all from 2026:

| Room | Old decoder, frames that count up by 1 | UART decoder |
|---|---|---|
| NBU sleep (ch 03) | 33–47% | 100% |
| NBU lounge (ch 05) | 87–99% | 100% |
| Clinic research room (ch 03) | 57–85% | 100% |
| Clinic programming room (ch 03) | 77–98% | 100% |

In one recording per room we compared the two decoders frame by frame. Almost every wrong frame from the old decoder had a wrong byte 1, usually in bit 0. Some had a wrong byte 2, also in bit 0. A full 26-minute recording decodes in 0.4 s.

The gap-filling and filtering steps after decoding repair or drop many of these misreads, which is probably why synced videos still came out. The audio-loss reports in this section were made with the old decoder.

---

## The old decoder (`decode_by_block`), kept for reference

The rest of this page describes the old fixed-offset decoder. `parse_counts` no longer uses it.

> Example clip: recorded in **`nbu_lounge`** (source: `TRBD002_08062025-03.mp3`, path on Elias: `/mnt/datalake/data/TRBD-53761/TRBD002/NBU/2025-08-07/audio/lounge/TRBD002_08062025-03.mp3`, clipped with a 1-second window and converted to WAV for plotting).

---

## Why we flip the entire sequence first (the key idea)

Detecting a reliable **start-of-block** is easier if we conceptually "look from the end." Empirically, when scanning backward on the original stream, the **drop to `0`** marks the block start (payload comes first, then padding).

To keep the scan simple, we **globally flip** the binary stream once, scan forward in that flipped space, then map indices and ID order back to the original timeline.

Per-window flips (if enabled by the site preset) are only to ensure each sampled byte is read **MSB → LSB**.

---

## High-level algorithm (pseudocode)

```text
1) Read audio (wav/mp3) → mono float32 in [-1..1]
2) Normalize to [0,1]; threshold → binary stream (0/1)

3) Global flip (reverse entire binary stream):
   Rationale: scanning forward on the flipped stream is equivalent to
   scanning backward on the original and makes detecting block starts easy.

4) Scan the flipped stream:
   while i + W <= N:
     if stream[i] == 0:
        win = stream[i : i + W]
        if flip_window: win = reverse(win)

        # Sample 5 anchors × 7 taps each
        # Interpret taps MSB→LSB to get 5 values in [0..127]
        # Concatenate b5‖b4‖b3‖b2‖b1 → one 35-bit frame ID

        record (ID, start=i, end=i+W)
        i += stride
     else:
        i += 1

5) Map ranges back to original timeline and reverse the list of IDs/ranges
   so outputs are chronological.

6) Write CSV: serial,start_sample,end_sample
```

---

## Visual tour: from raw wave to 35-bit IDs

> The figures below are produced by `scripts/tools/make_serial_plots.py` and saved under  
> `../../assets/serial/`.

### 1) Raw serial audio (overview)
Short “bursty” plateaus carry the embedded bits.

![Raw serial audio (overview)](../../assets/serial/step01_raw.png)

### 2) From wave to binary
Normalize to `[0,1]` and pick a threshold (default `0.5`):

![Normalized to [0,1] with threshold](../../assets/serial/step02_normalized.png)

Then binarize to get the decoder’s 0/1 stream (original, pre-flip):

![Binarized stream (original, pre-flip)](../../assets/serial/step03_binary_preflip.png)

### 3) Global flip (why & effect)
We reverse the **entire** 0/1 stream so that the **first `0`** we see while scanning forward corresponds to a **start-of-block** (equivalently: scanning backward on the original and firing on 1→0 drops).

![Binarized scan stream](../../assets/serial/step04_binary_scanstream.png)

### 4) Window selection on the scanning stream
Take windows of length **`W`** (site-specific; for **nbu_lounge** we use **231**) and hop by **`stride ≈ 1100`**.

![Window scan on scan-stream](../../assets/serial/step05_scanstream_windows.png)

### 5) Same windows mapped back to original time
For intuition, the same windows (starts/ends) shown on the original (pre-flip) axis:

![Windows on original axis](../../assets/serial/step06_original_windows.png)

### 6) Zoom one decoded block (original time)
Zoom around a specific chronological block (by index), shading the exact sampling window:

![Zoom raw (original time)](../../assets/serial/step07_zoom_raw.png)

Zoomed binary view of the same region:

![Zoom binary (original time)](../../assets/serial/step08_zoom_binary.png)

### 7) Inside the window: anchors, taps, and bit order
The actual window used for sampling (after optional per-window flip to guarantee MSB→LSB).  
We annotate **5 groups** (anchors) × **7 taps** each (dots), labeling **G1 (MSB)** through **G5 (LSB)** and listing the computed 7-bit byte values plus the concatenated **35-bit ID**. The bits are sampled based on empirical anchor points and offsets (counting backwards). Across NBU sleep room, NBU lounge, and Jamail, we use `anchors=[6, 53, 100, 147, 194]` and `offsets=[4, 9, 14, 19, 23, 28, 33, 37]` but we only sample the first 7 bits.

![Window with anchors/taps and bit annotations](../../assets/serial/step09_window_taps.png)

---

## MSB vs LSB — how bits become numbers

- **MSB (Most Significant Bit)**: left-most bit (largest weight).  
- **LSB (Least Significant Bit)**: right-most bit (smallest weight).

Example 7-bit pattern (MSB→LSB): `1 0 1 1 0 0 1`  
Value = `1·2^6 + 0·2^5 + 1·2^4 + 1·2^3 + 0·2^2 + 0·2^1 + 1·2^0 = 89`.

The decoder explicitly orders taps MSB→LSB.

---

## Preset + constants for `nbu_lounge` (empirical)

| Parameter | Meaning | Value / Note |
|---|---|---|
| `site` | Preset selection | `nbu_lounge` |
| `W` | **Sampling window length** | **231** |
| `stride` | Hop between starts | **≈ 1100** |
| Anchors (1-based) | Fixed positions inside the window | `[6, 53, 100, 147, 194]` |
| Tap offsets (1-based) | 8 documented; we use first **7** | `[4, 9, 14, 19, 23, 28, 33, 37]` |
| `flip_signal` | Reverse entire stream before scan? | **True** (so “first 0” is start) |
| `flip_window` | Reverse each window before taps? | **True** (guarantee MSB→LSB) |
| `threshold` | Binarization threshold in `[0,1]` | **0.5** typical (try 0.4–0.6) |

---

## Appendix: expected images (fresh run)

```
../../assets/serial/
  step01_raw.png
  step02_normalized.png
  step03_binary_preflip.png
  step04_binary_scanstream.png
  step05_scanstream_windows.png
  step06_original_windows.png
  step07_zoom_raw.png
  step08_zoom_binary.png
  step09_window_taps.png
```
