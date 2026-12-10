# Decoding the serial from audio

The sync box sends each video frame's ID as serial data on one audio channel. `serial_channel` in `scripts/sites.py` says which channel. `scripts/decode/wavfileparser.py` reads the IDs back out, and `parse_counts` writes one CSV row per frame.

## The signal

- 9600 baud, 8N1: one start bit, 8 data bits, one stop bit. The line idles high.
- 5 bytes per video frame, about 29.5 frames per second.
- Each byte carries 7 bits of the frame ID in its low 7 bits. Byte 1 holds the lowest 7 bits, and bits arrive LSB first.
- At 44.1 kHz one bit lasts 44100 / 9600 = 4.59 samples, so one byte lasts about 46 samples. In the recordings, consecutive start bits are 46 to 48 samples apart.
- Between frames the line stays high for about 1270 samples.

Raw serial audio, then the same audio normalized to [0, 1] and thresholded at 0.5:

![Raw serial audio](../../assets/serial/step01_raw.png)

![Normalized, with threshold](../../assets/serial/step02_normalized.png)

![Binarized](../../assets/serial/step03_binary_preflip.png)

## How `decode_uart` reads it

1. Normalize the channel to [0, 1] and threshold at 0.5. If most samples come out low, invert them, since the line idles high.
2. A frame starts at the first falling edge after at least 100 bit times (459 samples) of high.
3. For each byte, find the falling edge of its start bit. Read data bits 0 to 6 at their centres, 1.5 to 7.5 bit times after the edge. The stop bit, 9.5 bit times after the edge, must read high.
4. The next byte's start bit is the first falling edge within 4 bit times after the stop bit's centre.
5. The frame ID is byte1 + byte2·2^7 + byte3·2^14 + byte4·2^21 + byte5·2^28.
6. If a byte is missing or a stop bit reads low, the frame is dropped.

In the CSV, `start_sample` is the falling edge of the frame's first start bit and `end_sample` is the end of its last stop bit (exclusive). Every site goes through the same decoder; the site presets only affect the old decoder.

## Why the old decoder misread frames

The old decoder, `decode_by_block`, finds the last low sample of each frame and reads all 35 bits at fixed offsets counted back from it. Its offsets assume each byte starts 47 samples after the one before. In the recordings that spacing is 46 to 48 samples, so a tap drifts further from its bit the further it sits from the end of the frame. Byte 1 bit 0 sits furthest from the end.

Byte 1 bit 0 covers samples 4.1 to 8.7 after the frame's first falling edge. In the lounge and clinic, the old decoder reads it at sample 5, right at the start of the bit. Sleep-room frames are 1 sample shorter (usually 226 samples from first start bit to last low sample, against 227 elsewhere), so there it reads sample 4, which is still the start bit.

We ran both decoders on 60 s from the middle of 3 or 4 recordings per room, all from 2026:

| Room | Old decoder: frames that count up by 1 | UART decoder |
|---|---|---|
| NBU sleep (ch 03) | 33–47% | 100% |
| NBU lounge (ch 05) | 87–99% | 100% |
| Clinic research room (ch 03) | 57–85% | 100% |
| Clinic programming room (ch 03) | 77–98% | 100% |

We also compared the two decoders frame by frame on one recording per room. Almost every frame the old decoder got wrong had a wrong byte 1, usually bit 0. Some also had a wrong bit 0 in byte 2.

Gap filling and filtering after the decode repair or drop many of these misreads, which is probably why synced videos still came out. The audio-loss reports in this section were made with the old decoder.

## Full-recording test

We decoded every 2026 serial-channel WAV from four patients in full, 1,495 files and 617 hours. One file would not open (libsndfile rejected its header). One NBU stay had no serial on the sleep-room channel at all, so its 50 files gave only noise (about 0.3 frames/s). The table leaves that stay out.

| Room | Files | Hours | Frames | Misread frames | Gaps (frames missing) | Backward steps or jumps of 1000+ |
|---|---|---|---|---|---|---|
| NBU sleep | 816 | 355.2 | 37,709,112 | 1 | 314 (6,013) | 17 |
| NBU lounge | 440 | 185.8 | 19,592,975 | 0 | 2 (19) | 1 |
| Clinic, flat `audio/` folder | 34 | 9.3 | 985,826 | 0 | 3 (1,049) | 1 |
| Clinic programming room | 69 | 19.7 | 2,077,905 | 0 | 1 (55) | 1 |
| Clinic research room | 85 | 26.2 | 2,768,689 | 0 | 1 (108) | 0 |
| All | 1,444 | 596.3 | 63,134,507 | 1 | 321 (7,244) | 20 |

A misread frame is one whose value is off while the frames on either side count up by 1. A gap is a forward jump of 2 to 999. It means frames are missing from the audio, or the decoder dropped them because a stop bit read low. The decoder dropped 9,678 frames that way, and 8,888 of them came from one sleep-room file whose frames arrive at 22 per second instead of 29.5. That file has not been looked into yet. The last column counts the remaining steps that are not +1.

Decoding all 617 hours took 73 minutes of CPU time, including reading the files.

## The old decoder (`decode_by_block`)

`parse_counts` no longer calls it. It stays in `wavfileparser.py` for comparison, with its parameters in `block_preset` in `scripts/sites.py`. All three sites use the same values.

1. Normalize, threshold at 0.5, and reverse the whole 0/1 stream (`flip_signal`). Scanning forward on the reversed stream, the first 0 is the last low sample of a frame.
2. Take a window of `W` = 231 samples from there and reverse it back (`flip_window`).
3. Read 5 bytes × 7 bits at fixed positions in the window: byte anchors `[6, 53, 100, 147, 194]` plus bit offsets `[4, 9, 14, 19, 23, 28, 33]` (1-based; the preset lists an 8th offset, 37, which is not read).
4. Join the bytes into a 35-bit ID, skip ahead `stride` = 1100 samples, and repeat.
5. Reverse the IDs and sample ranges back into time order.

The figures below come from a 1-second NBU lounge clip and were made with `scripts/doc_helper/make_serial_plots.py`.

The reversed stream, and the 231-sample windows on it:

![Reversed stream](../../assets/serial/step04_binary_scanstream.png)

![Windows on the reversed stream](../../assets/serial/step05_scanstream_windows.png)

The same windows in time order:

![Windows in time order](../../assets/serial/step06_original_windows.png)

One frame, raw and binarized, with its window shaded:

![One frame, raw](../../assets/serial/step07_zoom_raw.png)

![One frame, binarized](../../assets/serial/step08_zoom_binary.png)

The 35 taps inside one window:

![Taps inside one window](../../assets/serial/step09_window_taps.png)
