//! Tests of [`crate::plus_highlights`]: the measures, the choice, and the commands on generated
//! sound with loud bursts at known times.

use std::sync::Arc;

use serde_json::json;

use super::*;

const SR: u32 = 48_000;

/// `seconds` of quiet hiss with a loud tone for one second at each of `bursts` (seconds).
fn sound(seconds: f64, bursts: &[f64]) -> Vec<f32> {
    let n = (seconds * f64::from(SR)) as usize;
    let mut x = 0x2545_F491u32;
    (0..n)
        .flat_map(|i| {
            let t = i as f64 / f64::from(SR);
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let hiss = (x as f32 / u32::MAX as f32 - 0.5) * 0.01;
            let loud = if bursts.iter().any(|b| t >= *b && t < b + 1.0) { (t * 440.0 * std::f64::consts::TAU).sin() as f32 * 0.6 } else { 0.0 };
            [hiss + loud, hiss + loud]
        })
        .collect()
}

/// A session with that sound as one clip on A1 from 0 s.
fn session(seconds: f64, bursts: &[f64]) -> Session {
    let mut s = Session::default();
    s.execute("file.newSequence", json!({"name": "raw", "audio": 2, "video": 1})).unwrap();
    let bytes: Arc<[u8]> = crate::previews::write_wav_f32(&sound(seconds, bursts), SR).into();
    let item = crate::commands::import_bytes(&mut s, "/raw.wav", bytes, None).unwrap();
    s.execute("timeline.place", json!({"item": item.0, "audioTrack": "A1", "seconds": 0.0})).unwrap();
    s
}

#[test]
fn the_measures_behave() {
    // loudness per quarter second: silence, then a full-scale square
    let ch = vec![[vec![0.0f32; 2000], vec![1.0f32; 2000]].concat()];
    let l = loudness(&ch, 8000);
    assert_eq!(l.len(), 2);
    assert!(l[0] < 1e-6 && (l[1] - 1.0).abs() < 1e-6, "{l:?}");
    assert_eq!(jumps(&[0.1, 0.5, 0.2]), vec![0.0, 0.4, 0.0]);
    // one wild value between calm ones is not movement
    assert_eq!(median3(&[0.1, 0.1, 9.0, 0.1, 0.1]), vec![0.1, 0.1, 0.1, 0.1, 0.1]);
    assert_eq!(difference(&[0.0, 1.0], &[1.0, 1.0]), 0.5);
    assert_eq!(difference(&[0.0], &[1.0, 1.0]), 0.0);
    // hostile numbers are survived
    assert!(loudness(&[vec![f32::NAN, f32::INFINITY, 1.0]], 1).iter().all(|v| v.is_finite()));
    assert!(loudness(&[], 8000).is_empty() && median3(&[]).is_empty());
    assert_eq!(ranks(&[1.0, 3.0, 2.0], &mut [1.0, 2.0, 3.0]), vec![0.0, 1.0, 0.5]);
}

#[test]
fn the_choice_takes_the_strongest_stretches_without_overlap() {
    // 40 hops (10 s): movement around hops 8..12, sound around 28..32
    let mut motion = vec![0.01f32; 40];
    let mut loud = vec![0.01f32; 40];
    for i in 8..12 {
        motion[i] = 1.0;
    }
    for i in 28..32 {
        loud[i] = 1.0;
    }
    let m = Measured { start: Tick::from_seconds_f64(100.0), hops: 40, loud: Some(loud), motion: Some(motion) };
    let picks = choose(&[m], 2, 1.0, 0.5, 0.5);
    assert_eq!(picks.len(), 2);
    let at: Vec<f64> = picks.iter().map(|p| p.start.seconds()).collect();
    assert!((at[0] - 102.0).abs() < 0.3 && (at[1] - 107.0).abs() < 0.3, "{at:?}");
    assert!(picks[0].motion > picks[0].sound && picks[1].sound > picks[1].motion);
    // never more than fit, never overlapping, and nothing from nothing
    let flat = Measured { start: Tick::ZERO, hops: 10, loud: Some(vec![0.5; 10]), motion: None };
    let picks = choose(&[flat], 50, 1.0, 1.0, 1.0);
    assert!(picks.len() <= 3 && picks.windows(2).all(|w| w[0].start + w[0].duration <= w[1].start), "{picks:?}");
    assert!(choose(&[], 5, 3.0, 1.0, 1.0).is_empty());
    assert!(choose(&[Measured { start: Tick::ZERO, hops: 0, loud: None, motion: None }], 5, 3.0, 1.0, 1.0).is_empty());
}

#[test]
fn loud_moments_are_marked() {
    let mut s = session(30.0, &[6.0, 17.0, 25.0]);
    let r = s.execute("sequence.markHighlights", json!({"count": 3, "seconds": 2.0})).unwrap();
    assert_eq!(r["highlights"].as_array().unwrap().len(), 3, "{r}");
    assert!(r.get("sequence").is_none());
    let seq = s.active_sequence().unwrap();
    let marks: Vec<(f64, f64)> = seq.markers.iter().map(|m| (m.start.seconds(), m.duration.seconds())).collect();
    assert_eq!(marks.len(), 3);
    for (burst, (start, dur)) in [6.0, 17.0, 25.0].iter().zip(&marks) {
        assert!(*start <= burst + 0.5 && start + dur >= burst + 0.5, "the burst at {burst} s is inside {start}..{}", start + dur);
        assert!((dur - 2.0).abs() < 1e-6);
    }
    assert!(seq.markers.iter().all(|m| m.name.starts_with("Highlight ") && m.comment.contains("sound")));
    // again: the old markers are replaced, a user's own marker stays
    s.execute("markers.add", json!({"seconds": 1.0, "name": "mine"})).ok();
    let own = s.active_sequence().unwrap().markers.len() - 3;
    s.execute("sequence.markHighlights", json!({"count": 2, "seconds": 2.0})).unwrap();
    assert_eq!(s.active_sequence().unwrap().markers.len(), 2 + own);
    // one undo step takes the markers away again
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.active_sequence().unwrap().markers.len(), 3 + own);
}

#[test]
fn the_highlights_sequence_holds_only_the_picked_stretches() {
    let mut s = session(30.0, &[6.0, 17.0, 25.0]);
    let raw = s.state.active_sequence.unwrap();
    let r = s.execute("sequence.findHighlights", json!({"count": 3, "seconds": 2.0})).unwrap();
    assert_eq!(r["name"], "raw Highlights");
    let made = s.state.active_sequence.unwrap();
    assert_ne!(made, raw);
    let seq = s.active_sequence().unwrap();
    assert!((seq.duration().seconds() - 6.0).abs() < 0.05, "three stretches of 2 s, got {}", seq.duration().seconds());
    let clips: Vec<(f64, f64, f64)> = seq.audio_tracks[0].items.iter().map(|i| (i.start.seconds(), i.duration.seconds(), i.source_in.seconds())).collect();
    assert_eq!(clips.len(), 3, "{clips:?}");
    // each piece plays the part of the source that holds its burst
    for (burst, (_, dur, source_in)) in [6.0, 17.0, 25.0].iter().zip(&clips) {
        assert!(*source_in <= burst + 0.5 && source_in + dur >= burst + 0.5, "{clips:?}");
    }
    let marks: Vec<f64> = seq.markers.iter().map(|m| m.start.seconds()).collect();
    assert_eq!(marks.len(), 3);
    assert!(marks.iter().zip([0.0, 2.0, 4.0]).all(|(a, b)| (a - b).abs() < 0.05), "{marks:?}");
    // the raw sequence is whole, with its markers
    let raw_seq = s.project.sequence(raw).unwrap();
    assert!((raw_seq.duration().seconds() - 30.0).abs() < 0.05);
    assert_eq!(raw_seq.markers.len(), 3);
    // a second run gets its own name
    s.state.active_sequence = Some(raw);
    assert_eq!(s.execute("sequence.findHighlights", json!({"count": 1})).unwrap()["name"], json!("raw Highlights (2)"));
}

#[test]
fn hostile_parameters_and_empty_sequences_are_refused_or_clamped() {
    let mut s = Session::default();
    assert!(s.execute("sequence.findHighlights", json!({})).is_err(), "no sequence");
    s.execute("file.newSequence", json!({"name": "empty"})).unwrap();
    let err = s.execute("sequence.findHighlights", json!({})).unwrap_err().to_string();
    assert!(err.contains("no footage"), "{err}");
    let mut s = session(8.0, &[3.0]);
    for p in [
        json!({"count": 0, "seconds": -5.0}),
        json!({"count": 18446744073709551615u64, "seconds": 1e300, "sound": -1.0, "motion": 1e300}),
        json!({"seconds": "x", "count": null, "sound": 0.0, "motion": 0.0}),
    ] {
        let r = s.execute("sequence.markHighlights", p.clone()).unwrap_or_else(|e| panic!("{p}: {e}"));
        assert!(!r["highlights"].as_array().unwrap().is_empty());
    }
    let err = s.execute("sequence.markHighlights", json!({"maxMinutes": 0.1})).unwrap_err().to_string();
    assert!(err.contains("limit"), "{err}");
}
