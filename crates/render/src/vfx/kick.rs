//! FilmCraft Plus ▸ Kick (definitions in `filmcraft_project::effect::plus`): effects that hit
//! hard in teasers, shorts and music videos. Glitch Hit, Warp Zoom, VHS Tape, Pixel Sort, Heat
//! Vision, LED Wall and Mirror Kaleidoscope.
//!
//! Conventions match [`super::plus`]: premultiplied linear f32 images, pixel sizes in "pixels at
//! HD width", looks judged by eye worked out on display-encoded straight colour. Every number a
//! project can hold is treated as hostile: clamped, and replaced when it is not finite.
//!
//! All seven are original FilmCraft algorithms and values.

use filmcraft_project::EffectInstance;
use rayon::prelude::*;

use super::fast::{dec, enc};
use super::plus::{beat_now, hd, seed_of};
use super::{FxCtx, Image, bv, chv, fv, hash01, luma, smoothstep};

/// A slider's value within `lo..=hi` (`def` when it is not a number).
fn num(e: &EffectInstance, id: &str, cx: &FxCtx, lo: f32, hi: f32, def: f32) -> f32 {
    let v = fv(e, id, cx);
    if v.is_finite() { v.clamp(lo, hi) } else { def }
}

/// A percent slider as 0..1.
fn part(e: &EffectInstance, id: &str, cx: &FxCtx) -> f32 {
    num(e, id, cx, 0.0, 100.0, 0.0) / 100.0
}

/// Seconds since the clip started (0 when unknown).
fn seconds(cx: &FxCtx) -> f64 {
    if cx.seconds.is_finite() { cx.seconds.clamp(0.0, 1e9) } else { 0.0 }
}

/// Straight display-encoded colour of a premultiplied linear pixel (black when transparent).
fn display(p: &[f32]) -> [f32; 3] {
    let a = p[3];
    if a <= 1e-6 {
        return [0.0; 3];
    }
    enc([p[0] / a, p[1] / a, p[2] / a])
}

/// The premultiplied linear pixel of a straight display colour.
fn linear(d: [f32; 3], a: f32) -> [f32; 4] {
    let c = dec(d);
    [c[0] * a, c[1] * a, c[2] * a, a]
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

// ================================================================== Glitch Hit

/// Is a glitch on right now? Its strength (0..1) and the number of the hit.
fn glitch_now(e: &EffectInstance, cx: &FxCtx, seed: u64) -> Option<(f32, i64)> {
    if bv(e, "always") {
        return Some((1.0, 0));
    }
    let len = f64::from(num(e, "length", cx, 0.01, 10.0, 0.12));
    if let Some((index, since, _, strength)) = beat_now(e, cx) {
        return (since >= 0.0 && since < len && strength > 1e-3).then_some((strength.clamp(0.0, 1.0) as f32, index));
    }
    // without music: one hit somewhere in each slot of 1 / rate seconds
    let slot = 1.0 / f64::from(num(e, "rate", cx, 0.05, 30.0, 1.5));
    let t = seconds(cx);
    let i = (t / slot).floor();
    let start = f64::from(hash01(i as i64, 3, 1, seed)) * (slot - len).max(0.0);
    let local = t - i * slot - start;
    (local >= 0.0 && local < len).then_some((1.0, i as i64))
}

pub fn glitch_hit(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let amount = num(e, "amount", cx, 0.0, 300.0, 100.0) / 100.0;
    if w == 0 || h == 0 || amount <= 1e-4 {
        return;
    }
    let seed = seed_of(e, cx);
    let Some((strength, hit)) = glitch_now(e, cx, seed) else { return };
    let k = amount * strength;
    let (tear, blocks, split, crush, lines) = (part(e, "tear", cx), part(e, "blocks", cx), part(e, "split", cx), part(e, "crush", cx), part(e, "lines", cx));
    // the pattern changes 24 times a second, whatever the frame rate: the stutter of a glitch
    let step = (seconds(cx) * 24.0).floor() as i64 ^ hit.wrapping_mul(7919);
    let (wf, hf) = (w as f32, h as f32);
    // bands of torn lines, a few to a dozen across the picture
    let band_h = (hf / (5.0 + 12.0 * hash01(step, 1, 2, seed))).max(2.0);
    // blocks about a tenth of the picture
    let (bw, bh) = ((wf / 9.0).max(2.0), (hf / 12.0).max(2.0));
    let shift = (split * k * 0.012 * wf * (0.5 + hash01(step, 5, 2, seed))).round() as isize;
    let src = img.clone();
    let at = |x: isize, y: isize| -> [f32; 4] {
        // lines wrap around, as a broken picture does
        let x = x.rem_euclid(w as isize) as usize;
        let y = y.clamp(0, h as isize - 1) as usize;
        src.get(x, y)
    };
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let band = (y as f32 / band_h) as i64;
        let mut dx = 0.0f32;
        if hash01(band, step, 11, seed) < tear * 0.55 {
            dx += (hash01(band, step, 12, seed) - 0.5) * 2.0 * wf * 0.14 * k;
        }
        if hash01(y as i64, step, 13, seed) < tear * 0.12 {
            dx += (hash01(y as i64, step, 14, seed) - 0.5) * wf * 0.03 * k;
        }
        let crushed = hash01(band, step, 15, seed) < crush * 0.35 * k.min(1.0);
        let dim = if y % 3 == 0 { 1.0 - lines * 0.6 * k.min(1.0) } else { 1.0 };
        let by = (y as f32 / bh) as i64;
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let bx = (x as f32 / bw) as i64;
            let (mut sx, mut sy) = (x as f32 + dx, y as f32);
            if hash01(bx, by, step.wrapping_add(21), seed) < blocks * 0.22 * k.min(1.0) {
                sx += (hash01(bx, by, step.wrapping_add(22), seed) - 0.5) * 2.0 * bw * 1.5;
                sy += (hash01(bx, by, step.wrapping_add(23), seed) - 0.5) * 2.0 * bh * 0.8;
            }
            let (sx, sy) = (sx.round() as isize, sy.round() as isize);
            let g = at(sx, sy);
            let mut out = if shift != 0 {
                let (r, b) = (at(sx - shift, sy), at(sx + shift, sy));
                [r[0], g[1], b[2], g[3].max(r[3]).max(b[3])]
            } else {
                g
            };
            if crushed && out[3] > 1e-6 {
                // a band with far too few colours
                let d = display(&out);
                let q = |v: f32| (v * 3.0).round() / 3.0;
                out = linear([q(d[0]), q(d[1]), q(d[2])], out[3]);
            }
            px[0] = out[0] * dim;
            px[1] = out[1] * dim;
            px[2] = out[2] * dim;
            px[3] = out[3];
        }
    });
}

// ================================================================== Warp Zoom

pub fn warp_zoom(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let amount = num(e, "amount", cx, 0.0, 300.0, 100.0) / 100.0;
    if w == 0 || h == 0 || amount <= 1e-4 {
        return;
    }
    let decay = f64::from(num(e, "decay", cx, 0.02, 10.0, 0.3));
    // how hard it hits right now: on the beat, at the clip start, or all the time (keyframes)
    let env = match beat_now(e, cx) {
        Some((_, since, _, strength)) => (since / 0.012).clamp(0.0, 1.0) * (-since / decay * 3.0).exp() * strength,
        None if bv(e, "start_hit") => (-seconds(cx) / decay * 3.0).exp(),
        None => 1.0,
    };
    let k = amount * env.clamp(0.0, 1.0) as f32;
    if k <= 2e-3 {
        return;
    }
    let zoom = (num(e, "zoom", cx, 0.0, 80.0, 12.0) / 100.0 * k).min(0.9);
    let streak = part(e, "streaks", cx) * k * 0.22;
    let fringe = part(e, "fringe", cx) * k * 0.05;
    let c = crate::effects::point(e, "center", cx, img);
    let (cx0, cy0) = (if c.x.is_finite() { c.x as f32 } else { w as f32 / 2.0 }, if c.y.is_finite() { c.y as f32 } else { h as f32 / 2.0 });
    // enough samples that the streak has no steps: about one every 1.5 pixels at the far corner
    let reach = (w as f32).hypot(h as f32) * (streak + fringe);
    let taps = ((reach / 1.5).ceil() as usize).clamp(1, 8);
    let src = img.clone();
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let vy = y as f32 + 0.5 - cy0;
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let vx = x as f32 + 0.5 - cx0;
            let mut acc = [0.0f32; 4];
            let mut wsum = [0.0f32; 4];
            // neighbouring pixels start at other points along the streak, so eight samples
            // show no steps
            let jitter = ((x * 5 + y * 3) % 8) as f32 / 8.0;
            for i in 0..taps {
                let t = if taps > 1 { ((i as f32 + jitter) / taps as f32).min(1.0) } else { 0.0 };
                let s = 1.0 - zoom - (streak + fringe) * t;
                let p = src.sample_bilinear_clamped(cx0 + vx * s - 0.5, cy0 + vy * s - 0.5);
                // the streak fades outwards; red leads and blue trails for the colour fringe
                let base = 1.0 - 0.6 * t;
                let lean = if fringe > 0.0 { (t - 0.5) * 2.0 * (fringe / (streak + fringe)).min(1.0) } else { 0.0 };
                let wt = [base * (1.0 - lean).max(0.0), base, base * (1.0 + lean).max(0.0), base];
                for ch in 0..4 {
                    acc[ch] += p[ch] * wt[ch];
                    wsum[ch] += wt[ch];
                }
            }
            for ch in 0..4 {
                px[ch] = if wsum[ch] > 1e-6 { acc[ch] / wsum[ch] } else { px[ch] };
            }
        }
    });
}

// ================================================================== VHS Tape

/// A running mean over `r` neighbours on each side (edges repeated), shifted by `shift`.
fn smear(line: &[f32], r: usize, shift: isize, out: &mut [f32]) {
    let n = line.len();
    if n == 0 || out.len() != n {
        return;
    }
    let mut sums = Vec::with_capacity(n + 1);
    let mut acc = 0.0f64;
    sums.push(0.0);
    for v in line {
        acc += f64::from(*v);
        sums.push(acc);
    }
    for (x, o) in out.iter_mut().enumerate() {
        let c = x as isize - shift;
        let lo = (c - r as isize).clamp(0, n as isize - 1) as usize;
        let hi = (c + r as isize).clamp(0, n as isize - 1) as usize;
        let (lo, hi) = (lo.min(hi), hi.max(lo));
        *o = ((sums[hi + 1] - sums[lo]) / (hi + 1 - lo) as f64) as f32;
    }
}

pub fn vhs_tape(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let amount = num(e, "amount", cx, 0.0, 200.0, 100.0) / 100.0;
    if w == 0 || h == 0 || amount <= 1e-4 {
        return;
    }
    let k = hd(img) as f32;
    let seed = seed_of(e, cx);
    let t = seconds(cx);
    let frame = (t * 30.0).floor() as i64;
    let (bleed, soft, wobble, tracking, noise, lines, fade) = (
        part(e, "bleed", cx) * amount,
        part(e, "soft", cx) * amount,
        part(e, "wobble", cx) * amount,
        part(e, "tracking", cx) * amount,
        part(e, "noise", cx) * amount.min(1.5),
        (part(e, "lines", cx) * amount).min(1.0),
        (part(e, "fade", cx) * amount).min(1.0),
    );
    let chroma_r = (bleed * 14.0 * k).round().clamp(0.0, w as f32) as usize;
    let luma_r = (soft * 3.0 * k).round().clamp(0.0, w as f32) as usize;
    // the tracking bar rolls slowly up the picture
    let bar_y = (1.0 - (t * 0.21 + f64::from(hash01(7, 7, 7, seed))).fract()) as f32 * h as f32;
    let bar_h = (h as f32 * 0.07).max(2.0);
    let src = img.clone();
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let yf = y as f32;
        // how far this line is pulled sideways
        let mut dx = wobble * k * ((yf * 0.021 / k + t as f32 * 7.3).sin() * 1.6 + (hash01(y as i64 / 6, frame, 31, seed) - 0.5) * 3.0);
        let in_bar = 1.0 - ((yf - bar_y).abs() / bar_h).min(1.0);
        dx += tracking * in_bar * in_bar * 46.0 * k * (0.6 + 0.4 * hash01(y as i64, frame, 32, seed));
        // the head switch at the bottom edge of a tape
        let foot = ((yf - (h as f32 - 10.0 * k)) / (10.0 * k)).clamp(0.0, 1.0);
        dx += tracking * foot * 30.0 * k;
        let (mut ys, mut us, mut vs, mut alpha) = (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]);
        for x in 0..w {
            let p = src.sample_bilinear_clamped(x as f32 - dx, yf);
            let d = display(&p);
            let l = luma(d);
            ys[x] = l;
            us[x] = d[2] - l;
            vs[x] = d[0] - l;
            alpha[x] = p[3];
        }
        let (mut yb, mut ub, mut vb) = (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]);
        smear(&ys, luma_r, 0, &mut yb);
        // colour is far less sharp than brightness on tape, and lags to the right
        smear(&us, chroma_r, chroma_r as isize / 2, &mut ub);
        smear(&vs, chroma_r, chroma_r as isize / 2, &mut vb);
        let dim = if y % 2 == 1 { 1.0 - lines * 0.35 } else { 1.0 };
        // a white drop-out streak now and then
        let streak = hash01(y as i64, frame, 33, seed) < noise * 0.012 + tracking * in_bar * 0.25;
        let streak_x = hash01(y as i64, frame, 34, seed) * w as f32;
        let streak_len = (40.0 + 160.0 * hash01(y as i64, frame, 35, seed)) * k;
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let a = alpha[x];
            if a <= 1e-6 {
                px.copy_from_slice(&[0.0; 4]);
                continue;
            }
            let mut l = yb[x];
            let n = hash01(x as i64, y as i64, frame, seed) - 0.5;
            l += n * noise * 0.16;
            if streak && (x as f32 - streak_x) >= 0.0 && (x as f32 - streak_x) < streak_len {
                l = mix(l, 1.0, 0.8 * (1.0 - (x as f32 - streak_x) / streak_len));
            }
            // washed out: lifted blacks, tired colours
            let sat = 1.0 - fade * 0.35;
            l = mix(l, 0.08 + l * 0.9, fade);
            let (u, v) = (ub[x] * sat, vb[x] * sat);
            let (r, b) = (l + v, l + u);
            let g = (l - 0.2126 * r - 0.0722 * b) / 0.7152;
            px.copy_from_slice(&linear([r * dim, g * dim, b * dim], a));
        }
    });
}

// ================================================================== Pixel Sort

/// Sort the streaks of one line (4 values a pixel) whose brightness lies within `lo..=hi`.
fn sort_line(line: &mut [f32], lo: f32, hi: f32, longest: usize, reverse: bool, keys: &mut Vec<(f32, [f32; 4])>) {
    let n = line.len() / 4;
    let mut x = 0;
    while x < n {
        let bright = |i: usize| luma(display(&line[i * 4..i * 4 + 4]));
        let l = bright(x);
        if !(l >= lo && l <= hi) || line[x * 4 + 3] <= 1e-6 {
            x += 1;
            continue;
        }
        keys.clear();
        let start = x;
        while x < n && x - start < longest {
            let l = bright(x);
            if !(l >= lo && l <= hi) || line[x * 4 + 3] <= 1e-6 {
                break;
            }
            keys.push((l, [line[x * 4], line[x * 4 + 1], line[x * 4 + 2], line[x * 4 + 3]]));
            x += 1;
        }
        if keys.len() > 1 {
            keys.sort_unstable_by(|a, b| if reverse { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) });
            for (i, (_, p)) in keys.iter().enumerate() {
                line[(start + i) * 4..(start + i) * 4 + 4].copy_from_slice(p);
            }
        }
    }
}

/// The image with rows and columns swapped.
fn transposed(img: &Image) -> Image {
    let mut out = Image::new(img.h, img.w);
    if img.w == 0 || img.h == 0 {
        return out;
    }
    out.px.par_chunks_mut(img.h * 4).enumerate().for_each(|(x, col)| {
        for (y, px) in col.chunks_exact_mut(4).enumerate() {
            px.copy_from_slice(&img.get(x, y));
        }
    });
    out
}

pub fn pixel_sort(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let blend = part(e, "mix", cx);
    if w == 0 || h == 0 || blend <= 1e-4 {
        return;
    }
    let (a, b) = (part(e, "low", cx), part(e, "high", cx));
    let (lo, hi) = (a.min(b), a.max(b));
    let vertical = chv(e, "direction") == 1;
    let reverse = bv(e, "reverse");
    let span = if vertical { h } else { w };
    let longest = ((part(e, "length", cx) * span as f32).round() as usize).clamp(1, span);
    if longest < 2 {
        return;
    }
    let mut work = if vertical { transposed(img) } else { img.clone() };
    let line = work.w * 4;
    work.px.par_chunks_mut(line).for_each_init(Vec::new, |keys, row| sort_line(row, lo, hi, longest, reverse, keys));
    let sorted = if vertical { transposed(&work) } else { work };
    if sorted.px.len() != img.px.len() {
        return;
    }
    if blend >= 0.999 {
        *img = sorted;
    } else {
        img.px.par_iter_mut().zip(sorted.px.par_iter()).for_each(|(o, s)| *o += (*s - *o) * blend);
    }
}

// ================================================================== Heat Vision

/// A colour on a ramp of evenly spaced stops.
fn ramp(stops: &[[f32; 3]], v: f32) -> [f32; 3] {
    let n = stops.len();
    if n == 0 {
        return [v; 3];
    }
    let f = v.clamp(0.0, 1.0) * (n - 1) as f32;
    let i = (f as usize).min(n - 1);
    let j = (i + 1).min(n - 1);
    let t = f - i as f32;
    let (a, b) = (stops[i], stops[j]);
    [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)]
}

/// Cold to hot, as a thermal camera shows it.
const THERMAL: [[f32; 3]; 7] = [[0.0, 0.0, 0.12], [0.16, 0.0, 0.45], [0.55, 0.0, 0.6], [0.9, 0.1, 0.2], [1.0, 0.5, 0.0], [1.0, 0.92, 0.2], [1.0, 1.0, 1.0]];

pub fn heat_vision(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    let blend = part(e, "mix", cx);
    if w == 0 || h == 0 || blend <= 1e-4 {
        return;
    }
    let mode = chv(e, "mode");
    let contrast = num(e, "contrast", cx, -100.0, 100.0, 20.0) / 100.0;
    let noise = part(e, "noise", cx);
    let seed = seed_of(e, cx);
    let frame = (seconds(cx) * 30.0).floor() as i64;
    let k = hd(img) as f32;
    let (cx0, cy0) = (w as f32 / 2.0, h as f32 / 2.0);
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let a = px[3];
            if a <= 1e-6 {
                continue;
            }
            let d = display(px);
            // contrast around the middle, as a slider an editor expects
            let curve = |v: f32| {
                let v = v.clamp(0.0, 1.0);
                if contrast >= 0.0 { mix(v, v * v * (3.0 - 2.0 * v), contrast) } else { 0.5 + (v - 0.5) * (1.0 + contrast * 0.8) }
            };
            // sensor noise in blocks of about two HD pixels
            let cell = (2.0 * k).max(1.0);
            let n = (hash01((x as f32 / cell) as i64, (y as f32 / cell) as i64, frame, seed) - 0.5) * noise;
            let out = match mode {
                1 => {
                    // night vision: green phosphor, bright centre, lines
                    let l = curve((luma(d) * 1.6).powf(0.8) + n * 0.35);
                    let r = ((x as f32 - cx0) / cx0).hypot((y as f32 - cy0) / cy0);
                    let l = l * (1.0 - 0.75 * smoothstep(0.75, 1.35, r)) * if y % 3 == 0 { 0.85 } else { 1.0 };
                    [0.12 * l + 0.5 * l * l * l, l, 0.2 * l + 0.4 * l * l * l]
                }
                2 => {
                    // X-ray: the negative, cold
                    let l = curve(1.0 - luma(d) + n * 0.2);
                    [0.72 * l, 0.88 * l, l]
                }
                3 => {
                    // infrared film: what is green turns red and pink
                    let c =
                        [curve(d[1] * 1.25 + d[0] * 0.15 + n * 0.15), curve(d[0] * 0.6 + d[2] * 0.1 + n * 0.15), curve(d[2] * 0.85 + d[0] * 0.1 + n * 0.15)];
                    [c[0], c[1], c[2]]
                }
                _ => ramp(&THERMAL, curve(luma(d) + n * 0.25)),
            };
            let o = linear([mix(d[0], out[0], blend), mix(d[1], out[1], blend), mix(d[2], out[2], blend)], a);
            px.copy_from_slice(&o);
        }
    });
}

// ================================================================== LED Wall

pub fn led_wall(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    if w == 0 || h == 0 {
        return;
    }
    let cell = (num(e, "size", cx, 3.0, 400.0, 16.0) * hd(img) as f32).max(2.0);
    let shape = chv(e, "shape");
    let gap = part(e, "gap", cx);
    let glow = part(e, "glow", cx);
    let bright = num(e, "brightness", cx, 0.0, 400.0, 130.0) / 100.0;
    let cols = ((w as f32 / cell).ceil() as usize).clamp(1, w);
    let rows = ((h as f32 / cell).ceil() as usize).clamp(1, h);
    // the colour of each light: the mean of its part of the picture
    let mut lights = vec![[0.0f32; 4]; cols * rows];
    lights.par_chunks_mut(cols).enumerate().for_each(|(cy, line)| {
        let y0 = ((cy as f32 * cell) as usize).min(h - 1);
        let y1 = (((cy + 1) as f32 * cell).ceil() as usize).clamp(y0 + 1, h);
        for (cxi, light) in line.iter_mut().enumerate() {
            let x0 = ((cxi as f32 * cell) as usize).min(w - 1);
            let x1 = (((cxi + 1) as f32 * cell).ceil() as usize).clamp(x0 + 1, w);
            // a light is small: every other pixel of a big one is plenty
            let stride = (((x1 - x0) / 8).max(1), ((y1 - y0) / 8).max(1));
            let (mut acc, mut n) = ([0.0f32; 4], 0.0f32);
            for y in (y0..y1).step_by(stride.1) {
                for x in (x0..x1).step_by(stride.0) {
                    let p = img.get(x, y);
                    for ch in 0..4 {
                        acc[ch] += p[ch];
                    }
                    n += 1.0;
                }
            }
            if n > 0.0 {
                *light = [acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n];
            }
        }
    });
    let radius = (1.0 - gap).clamp(0.05, 1.0);
    let edge = (2.0 / cell).clamp(0.02, 0.5);
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let cy = ((y as f32 / cell) as usize).min(rows - 1);
        let v = ((y as f32 + 0.5) / cell - cy as f32) * 2.0 - 1.0;
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let cxi = ((x as f32 / cell) as usize).min(cols - 1);
            let u = ((x as f32 + 0.5) / cell - cxi as f32) * 2.0 - 1.0;
            let Some(l) = lights.get(cy * cols + cxi) else { continue };
            let dist = if shape == 0 { u.hypot(v) } else { u.abs().max(v.abs()) };
            let lit = 1.0 - smoothstep(radius - edge, radius + edge, dist);
            let mut c = [l[0], l[1], l[2]];
            if shape == 2 {
                // three stripes a light: red, green and blue, each showing only its own share
                let stripe = (((u + 1.0) / 2.0 * 3.0) as usize).min(2);
                for (ch, v) in c.iter_mut().enumerate() {
                    *v *= if ch == stripe { 3.0 } else { 0.0 };
                }
            }
            let g = lit * bright;
            let halo = glow * 0.35;
            px[0] = c[0] * g + l[0] * halo;
            px[1] = c[1] * g + l[1] * halo;
            px[2] = c[2] * g + l[2] * halo;
            px[3] = l[3];
        }
    });
}

// ================================================================== Kaleidoscope

/// A coordinate folded back into `0..n` like a picture between two mirrors.
fn fold(v: f32, n: f32) -> f32 {
    if n <= 1.0 || !v.is_finite() {
        return 0.0;
    }
    let m = v.rem_euclid(2.0 * n);
    (if m > n { 2.0 * n - m } else { m }).clamp(0.0, n - 1.0)
}

pub fn kaleidoscope(img: &mut Image, e: &EffectInstance, cx: &FxCtx) {
    let (w, h) = (img.w, img.h);
    if w == 0 || h == 0 {
        return;
    }
    let n = num(e, "segments", cx, 2.0, 32.0, 6.0).round();
    let spin = f64::from(num(e, "spin", cx, -720.0, 720.0, 0.0)) * seconds(cx);
    let rot = ((f64::from(num(e, "rotation", cx, -36000.0, 36000.0, 0.0)) + spin).rem_euclid(360.0)).to_radians() as f32;
    let zoom = num(e, "zoom", cx, 10.0, 1000.0, 100.0) / 100.0;
    let c = crate::effects::point(e, "center", cx, img);
    let (cx0, cy0) = (if c.x.is_finite() { c.x as f32 } else { w as f32 / 2.0 }, if c.y.is_finite() { c.y as f32 } else { h as f32 / 2.0 });
    let seg = std::f32::consts::TAU / n;
    let src = img.clone();
    img.px.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let vy = y as f32 + 0.5 - cy0;
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let vx = x as f32 + 0.5 - cx0;
            let r = vx.hypot(vy) / zoom;
            // the angle folded into one slice, every second slice mirrored
            let mut a = (vy.atan2(vx) - rot).rem_euclid(seg);
            if a > seg / 2.0 {
                a = seg - a;
            }
            let a = a + rot;
            let sx = fold(cx0 + r * a.cos() - 0.5, w as f32);
            let sy = fold(cy0 + r * a.sin() - 0.5, h as f32);
            px.copy_from_slice(&src.sample_bilinear_clamped(sx, sy));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_project::{ParamValue, find_effect};
    use filmcraft_time::Tick;

    const IDS: [&str; 7] = ["glitch_hit", "warp_zoom", "vhs_tape", "pixel_sort", "heat_vision", "led_wall", "mirror_kaleidoscope"];

    fn cx_at(seconds: f64) -> FxCtx<'static> {
        FxCtx { t: Tick::ZERO, px_scale: 1.0, seconds, timecode: "", clip_name: "", project: None, env: None, frame_rate: 30.0, working: Default::default() }
    }

    /// A picture with colour, a bright and a dark half, and a transparent corner.
    fn picture(w: usize, h: usize) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f32 / w.max(1) as f32, y as f32 / h.max(1) as f32);
                let a = if x < w / 8 && y < h / 8 { 0.0 } else { 1.0 };
                let c = [u * a, v * 0.8 * a, (1.0 - u) * 0.6 * a, a];
                img.px[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&c);
            }
        }
        img
    }

    fn effect(id: &str, set: &[(&str, ParamValue)]) -> EffectInstance {
        let mut e = find_effect(id).expect("effect").instance();
        for (k, v) in set {
            e.param_mut(k).unwrap_or_else(|| panic!("{id} has {k}")).value = v.clone();
        }
        e
    }

    fn run(id: &str, set: &[(&str, ParamValue)], seconds: f64, w: usize, h: usize) -> Image {
        let mut img = picture(w, h);
        super::super::apply(&mut img, &effect(id, set), &cx_at(seconds));
        img
    }

    fn differs(a: &Image, b: &Image) -> bool {
        a.px.iter().zip(&b.px).any(|(x, y)| (x - y).abs() > 1e-3)
    }

    fn sound(img: &Image, what: &str) {
        assert!(img.px.iter().all(|v| v.is_finite()), "{what}: finite");
        assert!(img.px.chunks_exact(4).all(|p| (-1e-4..=1.0 + 1e-4).contains(&p[3])), "{what}: alpha in range");
    }

    #[test]
    fn every_kick_effect_changes_the_picture_and_stays_sound() {
        let on = ParamValue::Bool(true);
        for id in IDS {
            // (the test picture already rises in brightness downwards: sort it the other way)
            let set: Vec<(&str, ParamValue)> = match id {
                "glitch_hit" => vec![("always", on.clone())],
                "pixel_sort" => vec![("reverse", on.clone())],
                _ => vec![],
            };
            let out = run(id, &set, 0.05, 160, 90);
            sound(&out, id);
            assert!(differs(&out, &picture(160, 90)), "{id} changes the picture");
            // the same frame twice is the same picture
            assert!(!differs(&out, &run(id, &set, 0.05, 160, 90)), "{id} is repeatable");
        }
    }

    /// Writes each effect on a picture as PPM files, to look at: set `FILMCRAFT_KICK_IN` to a
    /// binary PPM (P6, 8 bit) and `FILMCRAFT_KICK_OUT` to a folder. Prints the time per frame.
    #[test]
    #[ignore = "writes preview pictures; needs FILMCRAFT_KICK_IN and FILMCRAFT_KICK_OUT"]
    fn previews() {
        let (Ok(input), Ok(out)) = (std::env::var("FILMCRAFT_KICK_IN"), std::env::var("FILMCRAFT_KICK_OUT")) else { return };
        let data = std::fs::read(input).expect("picture");
        let mut parts = data.splitn(4, |b| *b == b'\n');
        let (_, size, _, body) = (parts.next(), parts.next().expect("size"), parts.next(), parts.next().expect("pixels"));
        let size: Vec<usize> = String::from_utf8_lossy(size).split_whitespace().map(|v| v.parse().expect("number")).collect();
        let (w, h) = (size[0], size[1]);
        let mut src = Image::new(w, h);
        for (p, c) in src.px.chunks_exact_mut(4).zip(body.chunks_exact(3)) {
            let l = dec([f32::from(c[0]) / 255.0, f32::from(c[1]) / 255.0, f32::from(c[2]) / 255.0]);
            p.copy_from_slice(&[l[0], l[1], l[2], 1.0]);
        }
        let on = ParamValue::Bool(true);
        let cases: Vec<(&str, &str, Vec<(&str, ParamValue)>, f64)> = vec![
            ("glitch_hit", "glitch_hit", vec![("always", on.clone())], 0.4),
            ("warp_zoom", "warp_zoom", vec![], 0.03),
            ("vhs_tape", "vhs_tape", vec![], 1.3),
            ("pixel_sort", "pixel_sort", vec![], 0.0),
            ("heat_vision", "heat_thermal", vec![], 0.0),
            ("heat_vision", "heat_night", vec![("mode", ParamValue::Choice(1))], 0.0),
            ("heat_vision", "heat_xray", vec![("mode", ParamValue::Choice(2))], 0.0),
            ("heat_vision", "heat_infrared", vec![("mode", ParamValue::Choice(3))], 0.0),
            ("led_wall", "led_round", vec![], 0.0),
            ("led_wall", "led_stripes", vec![("shape", ParamValue::Choice(2))], 0.0),
            ("mirror_kaleidoscope", "kaleidoscope", vec![], 0.0),
        ];
        for (id, name, set, seconds) in cases {
            let mut img = src.clone();
            let t = std::time::Instant::now();
            super::super::apply(&mut img, &effect(id, &set), &cx_at(seconds));
            println!("{name}: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
            let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
            for p in img.px.chunks_exact(4) {
                let d = enc([p[0], p[1], p[2]]);
                ppm.extend(d.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
            }
            std::fs::write(format!("{out}/{name}.ppm"), ppm).expect("write");
        }
    }

    #[test]
    fn tiny_and_empty_pictures_are_survived() {
        let on = ParamValue::Bool(true);
        for id in IDS {
            for (w, h) in [(0, 0), (1, 1), (1, 7), (7, 1), (3, 2)] {
                let set: Vec<(&str, ParamValue)> = if id == "glitch_hit" { vec![("always", on.clone())] } else { vec![] };
                sound(&run(id, &set, 0.2, w, h), &format!("{id} {w}x{h}"));
            }
        }
    }

    #[test]
    fn hostile_values_are_survived() {
        for id in IDS {
            let def = find_effect(id).expect("effect");
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e300, 0.0] {
                let mut e = def.instance();
                for p in e.params.values_mut() {
                    p.value = match p.value {
                        ParamValue::Float(_) => ParamValue::Float(bad),
                        ParamValue::Vec2(_) => ParamValue::Vec2(filmcraft_geom::Vec2::new(bad, bad)),
                        ParamValue::Choice(_) => ParamValue::Choice(99),
                        ParamValue::Bool(_) => ParamValue::Bool(true),
                        ref other => other.clone(),
                    };
                }
                for seconds in [0.0, 0.3, f64::NAN, 1e30] {
                    let mut img = picture(48, 27);
                    super::super::apply(&mut img, &e, &cx_at(seconds));
                    sound(&img, &format!("{id} with {bad} at {seconds}"));
                }
            }
        }
    }

    #[test]
    fn amount_and_mix_at_zero_leave_the_picture_alone() {
        let zero = ParamValue::Float(0.0);
        for (id, param) in [("glitch_hit", "amount"), ("warp_zoom", "amount"), ("vhs_tape", "amount"), ("pixel_sort", "mix"), ("heat_vision", "mix")] {
            let out = run(id, &[(param, zero.clone())], 0.05, 64, 36);
            assert!(!differs(&out, &picture(64, 36)), "{id} at zero");
        }
    }

    #[test]
    fn glitch_hits_come_and_go() {
        // at 2 hits a second, 0.1 s long: on for about a fifth of the frames
        let set = [("rate", ParamValue::Float(2.0)), ("length", ParamValue::Float(0.1))];
        let on = (0..120).filter(|f| differs(&run("glitch_hit", &set, *f as f64 / 30.0, 64, 36), &picture(64, 36))).count();
        assert!((10..=40).contains(&on), "{on} of 120 frames glitch");
        // on the beat: right after a beat, not between two
        let beat = [("sync", ParamValue::Choice(1)), ("bpm", ParamValue::Float(120.0))];
        assert!(differs(&run("glitch_hit", &beat, 0.52, 64, 36), &picture(64, 36)), "just after the beat");
        assert!(!differs(&run("glitch_hit", &beat, 0.8, 64, 36), &picture(64, 36)), "between beats");
    }

    #[test]
    fn warp_zoom_hits_at_the_clip_start_and_dies_away() {
        let strength = |s: f64| {
            let out = run("warp_zoom", &[], s, 96, 54);
            out.px.iter().zip(&picture(96, 54).px).map(|(a, b)| (a - b).abs() as f64).sum::<f64>()
        };
        assert!(strength(0.0) > strength(0.15) && strength(0.15) > strength(0.6), "fades out");
        assert!(strength(3.0) < 1e-3, "at rest later");
        // on the beat it comes back
        let beat = [("sync", ParamValue::Choice(1)), ("bpm", ParamValue::Float(120.0))];
        assert!(differs(&run("warp_zoom", &beat, 2.03, 96, 54), &picture(96, 54)));
    }

    #[test]
    fn pixel_sort_orders_streaks_and_keeps_every_pixel() {
        let out = run("pixel_sort", &[("direction", ParamValue::Choice(0)), ("low", ParamValue::Float(0.0)), ("high", ParamValue::Float(100.0))], 0.0, 64, 8);
        let src = picture(64, 8);
        // the opaque part of a row: the same pixels, now in rising brightness
        let row = |img: &Image, y: usize| -> Vec<[f32; 4]> { (0..64).map(|x| img.get(x, y)).filter(|p| p[3] > 0.5).collect() };
        let (got, want) = (row(&out, 5), row(&src, 5));
        assert_eq!(got.len(), want.len());
        let key = |p: &[f32; 4]| luma(display(p));
        assert!(got.windows(2).all(|w| key(&w[0]) <= key(&w[1]) + 1e-6), "sorted");
        let sum = |v: &[[f32; 4]]| v.iter().map(|p| f64::from(p[0] + p[1] + p[2])).sum::<f64>();
        assert!((sum(&got) - sum(&want)).abs() < 1e-3, "nothing lost");
        // vertical sorts columns, and a picture taller than wide works too
        sound(&run("pixel_sort", &[("direction", ParamValue::Choice(1))], 0.0, 9, 40), "tall");
    }

    #[test]
    fn heat_vision_maps_dark_to_cold_and_bright_to_hot() {
        let quiet = [("noise", ParamValue::Float(0.0)), ("contrast", ParamValue::Float(0.0))];
        let mut img = Image::filled(2, 1, [0.0, 0.0, 0.0, 1.0]);
        img.px[4..8].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        super::super::apply(&mut img, &effect("heat_vision", &quiet), &cx_at(0.0));
        let (cold, hot) = (img.get(0, 0), img.get(1, 0));
        assert!(cold[2] > cold[0] && cold[0] < 0.05, "dark is blue: {cold:?}");
        assert!(hot[0] > 0.9 && hot[1] > 0.9, "bright is white hot: {hot:?}");
        // every camera gives another picture
        let all: Vec<Image> = (0..4).map(|m| run("heat_vision", &[("mode", ParamValue::Choice(m))], 0.0, 32, 18)).collect();
        for i in 0..4 {
            for j in i + 1..4 {
                assert!(differs(&all[i], &all[j]), "cameras {i} and {j}");
            }
        }
    }

    #[test]
    fn led_wall_shows_lights_with_dark_gaps() {
        let mut img = Image::filled(64, 64, [0.5, 0.5, 0.5, 1.0]);
        let e = effect("led_wall", &[("size", ParamValue::Float(16.0)), ("gap", ParamValue::Float(40.0)), ("glow", ParamValue::Float(0.0))]);
        // 64 wide: a light is 16 / 1920 * 64 → the 2-pixel minimum, so use a full-HD-wide strip
        super::super::apply(&mut img, &e, &cx_at(0.0));
        sound(&img, "led wall");
        let mut wide = Image::filled(1920, 32, [0.5, 0.5, 0.5, 1.0]);
        super::super::apply(&mut wide, &e, &cx_at(0.0));
        // the middle of a light is lit, the corner between four lights is dark
        assert!(wide.get(8, 8)[1] > 0.5, "lit: {:?}", wide.get(8, 8));
        assert!(wide.get(16, 16)[1] < 0.05, "gap: {:?}", wide.get(16, 16));
    }

    #[test]
    fn kaleidoscope_is_mirrored_around_its_centre() {
        let out = run("mirror_kaleidoscope", &[("segments", ParamValue::Float(4.0))], 0.0, 64, 64);
        // four mirrors: left and right of the centre match, and so do above and below
        for (x, y) in [(10, 20), (25, 5), (30, 28)] {
            let (a, b, c) = (out.get(x, y), out.get(63 - x, y), out.get(x, 63 - y));
            for ch in 0..4 {
                assert!((a[ch] - b[ch]).abs() < 2e-2 && (a[ch] - c[ch]).abs() < 2e-2, "({x},{y}) channel {ch}: {a:?} {b:?} {c:?}");
            }
        }
    }
}
