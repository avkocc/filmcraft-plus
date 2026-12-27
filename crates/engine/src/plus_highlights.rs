//! FilmCraft Plus ▸ Find Highlights: the moments of raw footage worth looking at first.
//!
//! | command | menu | what it does |
//! |---|---|---|
//! | `sequence.findHighlights` | Sequence ▸ Highlights ▸ Find Highlights and Build a Sequence | marks the strongest moments of the clips in the sequence and opens a copy that holds only those moments |
//! | `sequence.markHighlights` | Sequence ▸ Highlights ▸ Mark Highlights Only | the markers, no new sequence |
//!
//! A moment is strong when it is loud, when the sound jumps, or when a lot moves in the picture.
//! Each clip's source is read once (sound at a low rate, a small picture four times a second),
//! every quarter second gets a score against the whole of the footage, and the best stretches
//! are picked without overlap. It finds candidates, not meaning: a good line said quietly in a
//! still frame is not found. The selected clips are analysed, or every clip when none is selected.
//!
//! Original FilmCraft work: no trained model, nothing sent anywhere.

use std::sync::Arc;

use filmcraft_media::{FrameRequest, MediaSource};
use filmcraft_project::{ItemKind, Label, Marker, MarkerId, MarkerKind, TrackId};
use filmcraft_time::{Tick, TimeRange};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, bool_p, f64_p, has_seq, u64_p};
use crate::{EngineError, Result, Session};

/// Seconds one score covers.
const HOP: f64 = 0.25;
/// The rate the sound is read at: loudness needs no treble.
const AUDIO_RATE: u32 = 8_000;
/// The width, in pixels, the picture is compared at.
const MOTION_WIDTH: u32 = 48;
/// What marks a marker as made here (its comment starts with this).
const TAG: &str = "FilmCraft Plus · Highlight";
const MENU: &[&str] = &["Sequence", "Highlights"];

// ------------------------------------------------------------------ the measures

/// Loudness per hop (root mean square over all channels) of `frames` samples a channel.
fn loudness(channels: &[Vec<f32>], rate: u32) -> Vec<f32> {
    let hop = ((f64::from(rate) * HOP) as usize).max(1);
    let len = channels.iter().map(Vec::len).min().unwrap_or(0);
    (0..len / hop)
        .map(|i| {
            let (mut sum, mut n) = (0.0f64, 0usize);
            for ch in channels {
                for v in ch.iter().skip(i * hop).take(hop) {
                    if v.is_finite() {
                        sum += f64::from(*v) * f64::from(*v);
                    }
                    n += 1;
                }
            }
            if n == 0 { 0.0 } else { (sum / n as f64).sqrt() as f32 }
        })
        .collect()
}

/// How much louder each hop is than the one before (0 when it is not): where the sound jumps.
fn jumps(loud: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; loud.len()];
    for i in 1..loud.len() {
        out[i] = (loud[i] - loud[i - 1]).max(0.0);
    }
    out
}

/// A small brightness picture of a frame (values as the eye weighs them).
fn small_luma(frame: &filmcraft_frame::VideoFrame) -> Vec<f32> {
    let n = (frame.width / MOTION_WIDTH.max(1)).max(1) as usize;
    let (_, _, px) = frame.to_linear_f32_decimated(n.next_power_of_two());
    px.chunks_exact(4).map(|p| (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 4.0).sqrt()).collect()
}

/// How different two small pictures are (0 when they cannot be compared).
fn difference(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}

/// The middle of each value and its neighbours: one wild value (a cut inside the footage, a
/// flash) does not count as movement.
fn median3(v: &[f32]) -> Vec<f32> {
    (0..v.len())
        .map(|i| {
            let (a, b, c) = (v[i.saturating_sub(1)], v[i], v[(i + 1).min(v.len() - 1)]);
            a.max(b).min(a.min(b).max(c))
        })
        .collect()
}

/// Each value's place among `all` values, 0 (the lowest) to 1 (the highest).
fn ranks(values: &[f32], all: &mut [f32]) -> Vec<f32> {
    all.sort_unstable_by(f32::total_cmp);
    if all.len() < 2 {
        return vec![0.0; values.len()];
    }
    values.iter().map(|v| all.partition_point(|x| x < v) as f32 / (all.len() - 1) as f32).collect()
}

// ------------------------------------------------------------------ one clip

/// A clip to analyse: where it lies and what it plays.
struct Target {
    start: Tick,
    duration: Tick,
    source_in: Tick,
    speed: f64,
    source: Arc<dyn MediaSource>,
}

/// What was measured for one clip, a value per hop of timeline time.
struct Measured {
    start: Tick,
    hops: usize,
    loud: Option<Vec<f32>>,
    motion: Option<Vec<f32>>,
}

fn measure(t: &Target) -> Measured {
    let hops = (t.duration.seconds() / HOP).floor().max(0.0) as usize;
    let info = t.source.info();
    // sound: the source range the clip plays, squeezed or stretched to timeline time by `speed`
    let loud = info.has_audio().then(|| {
        let rate = AUDIO_RATE;
        let first = t.source_in.to_units_floor(i64::from(rate));
        let frames = ((t.duration.seconds() * t.speed * f64::from(rate)) as usize).min(usize::MAX / 8);
        t.source.audio(first, frames, rate).ok().map(|buf| {
            // read at the source's pace, so a hop of timeline time is `speed` hops of sound
            let per_source_hop = loudness(&buf.channels, rate);
            (0..hops).map(|i| per_source_hop.get((i as f64 * t.speed) as usize).copied().unwrap_or(0.0)).collect::<Vec<f32>>()
        })
    });
    let motion = info.has_video().then(|| {
        let scale = info.video.as_ref().map_or(1.0, |v| (MOTION_WIDTH as f32 / v.width.max(1) as f32).clamp(1.0 / 64.0, 1.0));
        let mut last: Option<Vec<f32>> = None;
        let mut out = Vec::with_capacity(hops);
        for i in 0..hops {
            let time = t.source_in + Tick::from_seconds_f64(i as f64 * HOP * t.speed);
            let now = t.source.video_frame(FrameRequest { time, scale }).ok().map(|f| small_luma(&f));
            out.push(match (&last, &now) {
                (Some(a), Some(b)) => difference(a, b),
                _ => 0.0,
            });
            if now.is_some() {
                last = now;
            }
        }
        median3(&out)
    });
    Measured { start: t.start, hops, loud: loud.flatten(), motion }
}

// ------------------------------------------------------------------ choosing

/// A chosen stretch of the timeline.
#[derive(Clone, Debug, PartialEq)]
struct Pick {
    start: Tick,
    duration: Tick,
    /// 0..1 against all of the footage.
    score: f32,
    sound: f32,
    motion: f32,
}

/// The best `count` stretches of `seconds` each, without overlap, in timeline order.
fn choose(clips: &[Measured], count: usize, seconds: f64, w_sound: f32, w_motion: f32) -> Vec<Pick> {
    let all = |f: fn(&Measured) -> Option<&Vec<f32>>| clips.iter().filter_map(f).flatten().copied().collect::<Vec<f32>>();
    let mut all_loud = all(|m| m.loud.as_ref());
    let mut all_jump: Vec<f32> = clips.iter().filter_map(|m| m.loud.as_ref()).flat_map(|l| jumps(l)).collect();
    let mut all_motion = all(|m| m.motion.as_ref());
    let len = ((seconds / HOP).round() as usize).max(1);
    // (clip, first hop, score, sound, motion) of every stretch that fits its clip
    let mut found: Vec<(usize, usize, f32, f32, f32)> = Vec::new();
    for (c, m) in clips.iter().enumerate() {
        let sound = m.loud.as_ref().map(|l| {
            let (a, b) = (ranks(l, &mut all_loud), ranks(&jumps(l), &mut all_jump));
            a.iter().zip(&b).map(|(a, b)| 0.7 * a + 0.3 * b).collect::<Vec<f32>>()
        });
        let motion = m.motion.as_ref().map(|v| ranks(v, &mut all_motion));
        let at = |v: &Option<Vec<f32>>, i: usize| v.as_ref().and_then(|v| v.get(i)).copied();
        let score: Vec<f32> = (0..m.hops)
            .map(|i| match (at(&sound, i), at(&motion, i)) {
                (Some(s), Some(mo)) if w_sound + w_motion > 0.0 => (s * w_sound + mo * w_motion) / (w_sound + w_motion),
                (Some(s), None) => s,
                (None, Some(mo)) => mo,
                _ => 0.0,
            })
            .collect();
        if m.hops == 0 {
            continue;
        }
        let len = len.min(m.hops);
        // a stretch's score: its mean, so one loud instant in a dull stretch does not win
        let mean = |v: &[f32], from: usize| v.get(from..from + len).map_or(0.0, |s| s.iter().sum::<f32>() / len as f32);
        let none = vec![0.0; m.hops];
        for from in 0..=m.hops - len {
            found.push((c, from, mean(&score, from), mean(sound.as_ref().unwrap_or(&none), from), mean(motion.as_ref().unwrap_or(&none), from)));
        }
    }
    found.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    let mut taken: Vec<(usize, usize, usize)> = Vec::new();
    let mut picks = Vec::new();
    for (c, from, score, sound, motion) in found {
        if picks.len() >= count {
            break;
        }
        let Some(m) = clips.get(c) else { continue };
        let len = len.min(m.hops);
        if taken.iter().any(|(tc, a, b)| *tc == c && from < *b && *a < from + len) {
            continue;
        }
        taken.push((c, from, from + len));
        picks.push(Pick {
            start: m.start + Tick::from_seconds_f64(from as f64 * HOP),
            duration: Tick::from_seconds_f64(len as f64 * HOP),
            score,
            sound,
            motion,
        });
    }
    picks.sort_by_key(|p| p.start);
    // clips may overlap on the timeline (two tracks): keep the first of two stretches that do
    let mut out: Vec<Pick> = Vec::new();
    for p in picks {
        if out.last().is_none_or(|l| l.start + l.duration <= p.start) {
            out.push(p);
        }
    }
    out
}

// ------------------------------------------------------------------ the command

/// The clips to analyse: the selected ones, or all; video clips, or the sound clips when there
/// is no video at all. A sound clip linked to an analysed video clip is that clip's own sound.
fn targets(s: &Session, cmd: &str) -> Result<Vec<Target>> {
    let seq = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let provider = s.media.provider(s.project.clone(), s.services.clone());
    let chosen = &s.state.selection;
    let collect = |tracks: &[filmcraft_project::Track]| -> Vec<Target> {
        tracks
            .iter()
            .flat_map(|t| &t.items)
            .filter(|it| it.enabled && !it.reverse && (chosen.is_empty() || chosen.contains(&it.id)))
            .filter(|it| matches!(s.project.item(it.item).map(|p| &p.kind), Some(ItemKind::Media(_))))
            .filter_map(|it| {
                let source = filmcraft_render::SourceProvider::source(&provider, it.item)?;
                let speed = if it.speed.is_finite() && it.speed > 1e-6 { it.speed.min(100.0) } else { 1.0 };
                Some(Target { start: it.start, duration: it.duration, source_in: it.source_in, speed, source })
            })
            .collect()
    };
    let mut found = collect(&seq.video_tracks);
    if found.is_empty() {
        found = collect(&seq.audio_tracks);
    }
    if found.is_empty() {
        return Err(bad(cmd, if chosen.is_empty() { "the sequence holds no footage to analyse" } else { "the selected clips hold no footage to analyse" }));
    }
    Ok(found)
}

fn marker(id: u64, n: usize, p: &Pick) -> Marker {
    let why = match (p.sound >= 0.6, p.motion >= 0.6) {
        (true, true) => "sound and motion",
        (true, false) => "sound",
        (false, true) => "motion",
        _ => "mixed",
    };
    Marker {
        url: String::new(),
        author: String::new(),
        custom_color: None,
        id: MarkerId(id),
        start: p.start,
        duration: p.duration,
        name: format!("Highlight {n}"),
        comment: format!("{TAG} · {why} · {:.0} %", p.score * 100.0),
        kind: MarkerKind::Comment,
        color: if p.sound >= p.motion { Label::Mango } else { Label::Caribbean },
    }
}

fn is_ours(m: &Marker) -> bool {
    m.comment.starts_with(TAG)
}

fn find(s: &mut Session, p: &Value, cmd: &'static str, build: bool) -> Result<Value> {
    let count = u64_p(p, "count").unwrap_or(8).clamp(1, 200) as usize;
    let seconds = f64_p(p, "seconds").filter(|v| v.is_finite()).unwrap_or(3.0).clamp(0.5, 60.0);
    let weight = |k: &str, def: f64| (f64_p(p, k).filter(|v| v.is_finite()).unwrap_or(def).clamp(0.0, 100.0) / 100.0) as f32;
    let (w_sound, w_motion) = (weight("sound", 60.0), weight("motion", 40.0));
    let max_minutes = f64_p(p, "maxMinutes").filter(|v| v.is_finite()).unwrap_or(30.0).clamp(0.1, 600.0);
    let build = bool_p(p, "sequence").unwrap_or(build);
    let found = targets(s, cmd)?;
    let total: f64 = found.iter().map(|t| t.duration.seconds()).sum();
    if total > max_minutes * 60.0 {
        return Err(bad(
            cmd,
            format!("{:.0} minutes of footage is more than the {max_minutes:.0}-minute limit: select fewer clips, or pass a higher `maxMinutes`", total / 60.0),
        ));
    }
    let measured: Vec<Measured> = found.iter().map(measure).collect();
    let picks = choose(&measured, count, seconds, w_sound, w_motion);
    if picks.is_empty() {
        return Err(bad(cmd, "the clips are too short to pick from"));
    }
    let for_markers = picks.clone();
    s.edit_sequence("Find Highlights", move |q, ctx, _| {
        q.markers.retain(|m| !is_ours(m));
        for (i, p) in for_markers.iter().enumerate() {
            q.markers.push(marker(ctx.alloc(), i + 1, p));
        }
        q.markers.sort_by_key(|m| m.start);
        Ok(())
    })?;
    let list: Vec<Value> = picks
        .iter()
        .map(|p| json!({"seconds": p.start.seconds(), "duration": p.duration.seconds(), "score": (p.score * 100.0).round(), "sound": (p.sound * 100.0).round(), "motion": (p.motion * 100.0).round()}))
        .collect();
    let mut out = json!({"highlights": list, "clips": found.len(), "analysedSeconds": total.round()});
    if build {
        let made = build_sequence(s, &picks)?;
        out["sequence"] = made["sequence"].clone();
        out["name"] = made["name"].clone();
    }
    Ok(out)
}

/// A copy of the active sequence that holds only the picked stretches, one after another, and
/// becomes the active sequence. The original keeps its markers and is otherwise untouched.
fn build_sequence(s: &mut Session, picks: &[Pick]) -> Result<Value> {
    let seq_id = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let old = s.active_sequence().ok_or(EngineError::NoSequence)?.clone();
    let base = s.project.item(seq_id).map(|i| i.name.clone()).unwrap_or_default();
    let name = (1..1000u32)
        .map(|k| if k == 1 { format!("{base} Highlights") } else { format!("{base} Highlights ({k})") })
        .find(|n| !s.project.items.values().any(|i| &i.name == n))
        .unwrap_or_else(|| format!("{base} Highlights"));
    let end = old.duration();
    let mut copy = old;
    copy.markers.retain(|m| !is_ours(m));
    copy.mark_in = None;
    copy.mark_out = None;
    let id = s.edit("Build Highlights Sequence", |pr, st| {
        let label = pr.item(seq_id).map(|i| i.label).ok_or(EngineError::NoSequence)?;
        let bin = pr.root.parent_of(seq_id);
        let id = pr.add_item(&name, label, ItemKind::Sequence(Arc::new(copy)), bin);
        st.active_sequence = Some(id);
        if !st.open_sequences.contains(&id) {
            st.open_sequences.push(id);
        }
        st.selection.clear();
        Ok(id)
    })?;
    // what lies between the picks goes, from the end so earlier times stay true
    let mut gaps: Vec<TimeRange> = Vec::new();
    let mut at = Tick::ZERO;
    for p in picks {
        if p.start > at {
            gaps.push(TimeRange::new(at, p.start - at));
        }
        at = at.max(p.start + p.duration);
    }
    if end > at {
        gaps.push(TimeRange::new(at, end - at));
    }
    let picks = picks.to_vec();
    s.edit_sequence("Build Highlights Sequence", move |q, ctx, _| {
        // every track takes part, whatever is targeted; a locked track stays as it is
        let tracks: Vec<TrackId> = q.all_tracks().map(|t| t.id).collect();
        for gap in gaps.iter().rev() {
            filmcraft_edit::extract(q, &tracks, *gap, ctx);
        }
        let mut at = Tick::ZERO;
        for (i, p) in picks.iter().enumerate() {
            let moved = Pick { start: at, ..p.clone() };
            q.markers.push(marker(ctx.alloc(), i + 1, &moved));
            at += p.duration;
        }
        Ok(())
    })?;
    s.set_playhead(Tick::ZERO);
    s.events.push(crate::Event::OpenSequence(id));
    Ok(json!({"sequence": id.0, "name": name}))
}

pub fn commands() -> Vec<CommandSpec> {
    const PARAMS: &str = r#"{"count":u64?,"seconds":f64?,"sound":f64?,"motion":f64?,"maxMinutes":f64?,"sequence":bool?}"#;
    vec![
        CommandSpec {
            id: "sequence.findHighlights",
            label: "Find Highlights and Build a Sequence",
            menu: MENU,
            shortcut: None,
            params: PARAMS,
            enabled: has_seq,
            run: |s, p| find(s, p, "sequence.findHighlights", true),
            journal: true,
        },
        CommandSpec {
            id: "sequence.markHighlights",
            label: "Mark Highlights Only",
            menu: MENU,
            shortcut: None,
            params: PARAMS,
            enabled: has_seq,
            run: |s, p| find(s, p, "sequence.markHighlights", false),
            journal: true,
        },
    ]
}

#[cfg(test)]
#[path = "plus_highlights_tests.rs"]
mod tests;
