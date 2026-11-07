//! nix-visualizer
//!
//! Captures audio from a PipeWire sink, runs a real-input FFT -> aggregates
//! into log-spaced bands (narrow bands use interpolation, wide bands use
//! RMS blended with peak) -> normalizes to [0.001, bar_max] ->
//! frequency/volume-aware gravity-style fall -> writes one comma-separated
//! line of floats to stdout per frame, flushed immediately for Quickshell's
//! Process + SplitParser.
//!
//! Only five CLI options remain (sink, num-bars, bar-max, fft-size, fps).
//! Everything else is a compile-time constant (see "Tuning constants"), so
//! the optimizer can fold the math and the pipeline has no dead stages:
//! no zero-padding, no noise gate, no spatial-smoothing pass, no debug
//! branches, and the instant-attack case is a plain assignment.
//!
//! Architecture:
//!   - PipeWire thread: downmixes into a reusable scratch Vec and publishes
//!     it into a lock-free, single-producer overwrite ring (`SharedAudio`).
//!     No locks, no allocation in steady state.
//!   - Main thread: wakes at a fixed rate (--fps, drift-free deadlines),
//!     snapshots + windows the latest samples in one pass, runs the FFT
//!     pipeline, prints one line. Every per-frame buffer is allocated once.
//!
//! Power saving via signals:
//!   - SIGUSR2 -> pause (main thread sleeps on a Condvar; the PipeWire
//!     callback returns early). SIGUSR1 -> resume.
//!
//!   Test with:
//!     kill -USR2 <pid>   # pause
//!     kill -USR1 <pid>   # resume

use std::fmt::Write as FmtWrite;
use std::io::{self, Write};
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use realfft::RealFftPlanner;
use wide::f32x8;

use signal_hook::consts::signal::{SIGUSR1, SIGUSR2};
use signal_hook::iterator::Signals;

use pipewire as pw;
use pw::spa;
use pw::spa::param::audio::{AudioFormat, AudioInfoRaw};
use pw::spa::pod::Pod;
use pw::stream::StreamFlags;

// ---------------------------------------------------------------------
// Tuning constants (formerly CLI options)
// ---------------------------------------------------------------------

/// Lowest / highest frequency (Hz) of the log spacing.
const MIN_FREQ: f32 = 20.0;
const MAX_FREQ: f32 = 20000.0;
/// Band allocation warp (>1.0 gives more bars to high frequencies).
const FREQ_WARP: f32 = 1.2;
/// Peak share blended into RMS for wide (high-frequency) bands.
const PEAK_MIX: f32 = 0.5;
/// Dynamic range (dB below the running peak) mapped into the visible range.
const DYNAMIC_RANGE_DB: f32 = 36.0;
/// Base gravity for the lowest bar, extra gravity for the highest bar, and
/// the volume-dependent gravity boost.
const RELEASE: f32 = 0.75;
const RELEASE_HIGH_BOOST: f32 = 0.25;
const GRAVITY_DB_SCALE: f32 = 32.0;
/// 0 = shared global reference, 1 = fully per-band reference.
const BAND_INDEPENDENCE: f32 = 0.5;
/// Attack is fixed at 1.0 (instant rise): the new value is assigned
/// directly in `BarPipeline::process`.
/// Output decimals (the formatter below is specialised for 4).
const PRECISION: usize = 4;

// Derived constants (natural-log domain, see Normalizer notes below).
const LN_1E6: f32 = -13.815_511; // ln(1e-6)
const LN_FLOOR_INIT: f32 = -6.907_755; // ln(1e-3)
const LN_DECAY: f32 = -0.005_012_542; // ln(0.995), running-peak decay
const DB_PER_LN: f32 = 8.685_89; // 20 / ln(10)
const INV_RANGE: f32 = 1.0 / DYNAMIC_RANGE_DB;
/// ln-difference -> normalized [0, 1] scale: (db + RANGE) / RANGE folded
/// into one multiply-add, norm = (ln_v - ln_ref) * LN_TO_NORM + 1.
const LN_TO_NORM: f32 = DB_PER_LN * INV_RANGE;

// ---------------------------------------------------------------------
// CLI args
// ---------------------------------------------------------------------

#[derive(Parser, Debug, Clone)]
#[command(about = "PipeWire audio visualizer -> log-band bars -> stdout text stream")]
struct Args {
    /// PipeWire sink name, e.g. cava_sink or alsa_output.xxx.analog-stereo.
    /// A pactl-style "xxx.monitor" name is also accepted; the ".monitor"
    /// suffix is stripped automatically since target.object needs the
    /// sink's own node name.
    #[arg(long)]
    sink: String,

    /// Total number of output bars
    #[arg(long, default_value_t = 32)]
    num_bars: usize,

    /// Max value per bar (output range is [0.001, bar_max])
    #[arg(long, default_value_t = 1.0)]
    bar_max: f32,

    /// FFT window size (sample count), must be a power of two. Controls
    /// frequency resolution vs. latency. No zero-padding is applied.
    #[arg(long, default_value_t = 2048)]
    fft_size: usize,

    /// Output frame rate (lines per second)
    #[arg(long, default_value_t = 60.0)]
    fps: f64,
}

// ---------------------------------------------------------------------
// Pause control: SIGUSR2 -> main loop truly sleeps via Condvar;
//                SIGUSR1 -> wake and resume.
// ---------------------------------------------------------------------

struct PauseControl {
    paused: AtomicBool,
    lock: Mutex<()>,
    cond: Condvar,
}

impl PauseControl {
    fn new() -> Self {
        Self {
            paused: AtomicBool::new(false),
            lock: Mutex::new(()),
            cond: Condvar::new(),
        }
    }

    fn pause(&self) {
        self.paused.store(true, Ordering::Release);
    }

    fn resume(&self) {
        self.paused.store(false, Ordering::Release);
        // Take (and release) the lock before notifying so a waiter that has
        // checked `is_paused() == true` but not yet reached `wait()` cannot
        // miss the wakeup.
        drop(self.lock.lock().unwrap());
        self.cond.notify_all();
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Blocks (Condvar, no polling) while paused. Returns true if it
    /// actually blocked, so the caller can reset its frame schedule.
    fn block_while_paused(&self) -> bool {
        if !self.is_paused() {
            return false;
        }
        let mut guard = self.lock.lock().unwrap();
        while self.is_paused() {
            guard = self.cond.wait(guard).unwrap();
        }
        true
    }
}

/// Listens for SIGUSR1/SIGUSR2 on its own thread (no CPU while idle).
fn spawn_signal_listener(pause: Arc<PauseControl>) {
    thread::spawn(move || {
        let mut signals = Signals::new([SIGUSR1, SIGUSR2])
            .expect("failed to register SIGUSR1/SIGUSR2 handlers");

        for sig in signals.forever() {
            match sig {
                s if s == SIGUSR2 => pause.pause(),
                s if s == SIGUSR1 => pause.resume(),
                _ => {}
            }
        }
    });
}

// ---------------------------------------------------------------------
// Shared state: lock-free single-producer overwrite ring.
//
// The PipeWire callback is the only writer; the main thread is the only
// reader and copies "the latest N samples" without consuming anything
// (frames overlap). Samples are stored as f32 bits in AtomicU32 slots, so
// this is entirely safe Rust: relaxed per-slot accesses plus a seqlock-
// style pair of counters:
//
//   writer: claimed = new_end; fence(Release); write slots;
//           published = new_end (Release)
//   reader: end = published (Acquire); copy [end-n, end); fence(Acquire);
//           accept only if claimed - (end-n) <= capacity, i.e. the writer
//           has not (started to) overwrite the oldest slot we copied.
// ---------------------------------------------------------------------

struct SharedAudio {
    buf: Box<[AtomicU32]>,
    mask: usize,
    /// End position (exclusive) of the chunk currently being written.
    claimed: AtomicU64,
    /// End position (exclusive) of fully written data.
    published: AtomicU64,
    sample_rate: AtomicU32,
}

impl SharedAudio {
    fn new(min_capacity: usize) -> Self {
        let cap = min_capacity.next_power_of_two().max(1 << 12);
        Self {
            buf: (0..cap).map(|_| AtomicU32::new(0)).collect(),
            mask: cap - 1,
            claimed: AtomicU64::new(0),
            published: AtomicU64::new(0),
            sample_rate: AtomicU32::new(48000),
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Single-producer push (audio callback only).
    fn push_samples(&self, mut mono: &[f32]) {
        let mut w = self.published.load(Ordering::Relaxed);
        // A chunk larger than the whole ring: only its tail can survive.
        if mono.len() > self.capacity() {
            let skip = mono.len() - self.capacity();
            mono = &mono[skip..];
            w += skip as u64;
        }
        let new_end = w + mono.len() as u64;
        self.claimed.store(new_end, Ordering::Relaxed);
        fence(Ordering::Release);
        for (i, &s) in mono.iter().enumerate() {
            self.buf[(w as usize + i) & self.mask].store(s.to_bits(), Ordering::Relaxed);
        }
        self.published.store(new_end, Ordering::Release);
    }

    /// Copies the latest `out.len()` samples into `out`, multiplying each by
    /// the matching `window` coefficient in the same pass (snapshot and
    /// windowing fused). Returns false if not enough samples exist yet (or,
    /// very rarely, if the writer kept lapping us after a few retries).
    /// Does not consume anything.
    fn latest_windowed_into(&self, out: &mut [f32], window: &[f32]) -> bool {
        debug_assert_eq!(out.len(), window.len());
        let n = out.len() as u64;
        let cap = self.capacity() as u64;
        for _ in 0..4 {
            let end = self.published.load(Ordering::Acquire);
            if end < n {
                return false;
            }
            let start = end - n;
            // At most two contiguous segments (the ring may wrap once), so
            // the inner loops carry no per-element masking.
            let s = (start as usize) & self.mask;
            let first = (self.capacity() - s).min(out.len());
            let (out_a, out_b) = out.split_at_mut(first);
            let (win_a, win_b) = window.split_at(first);
            for ((o, x), &w) in out_a.iter_mut().zip(&self.buf[s..s + first]).zip(win_a) {
                *o = f32::from_bits(x.load(Ordering::Relaxed)) * w;
            }
            for ((o, x), &w) in out_b.iter_mut().zip(self.buf.iter()).zip(win_b) {
                *o = f32::from_bits(x.load(Ordering::Relaxed)) * w;
            }
            fence(Ordering::Acquire);
            if self.claimed.load(Ordering::Relaxed) - start <= cap {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------
// PipeWire user data
// ---------------------------------------------------------------------

struct StreamUserData {
    format: AudioInfoRaw,
    shared: Arc<SharedAudio>,
    pause: Arc<PauseControl>,
    channels: usize,
    /// Reusable downmix scratch (grown at most once per larger chunk).
    mono: Vec<f32>,
}

// ---------------------------------------------------------------------
// Log-band frequency mapping
// ---------------------------------------------------------------------

/// Computes num_bars+1 log-spaced frequency edges (see FREQ_WARP).
fn log_band_edges(num_bars: usize) -> Vec<f32> {
    let min_freq = MIN_FREQ.max(1.0);
    let max_freq = MAX_FREQ.max(min_freq * 1.01);
    let ratio = (max_freq / min_freq).ln();
    let warp = FREQ_WARP.max(0.01);
    (0..=num_bars)
        .map(|i| {
            let t = i as f32 / num_bars as f32;
            // f(t) = 1 - (1-t)^warp: warp>1 flattens the slope near t=1
            // (high freq) -> more bars allocated to high frequencies.
            let ft = 1.0 - (1.0 - t).powf(warp);
            min_freq * (ratio * ft).exp()
        })
        .collect()
}

/// Sum and max of a non-negative slice, 8 lanes at a time. A scalar f32
/// sum is a serial dependency chain and `f32::max` does not auto-vectorize.
#[inline]
fn sum_max_simd(slice: &[f32]) -> (f32, f32) {
    let chunks = slice.chunks_exact(8);
    let rem = chunks.remainder();
    let mut s = f32x8::ZERO;
    let mut m = f32x8::ZERO;
    for c in chunks {
        let v = f32x8::from(<[f32; 8]>::try_from(c).unwrap());
        s += v;
        m = m.max(v);
    }
    let mut sum = s.reduce_add();
    let mut mx = m.to_array().into_iter().fold(0.0f32, f32::max);
    for &p in rem {
        sum += p;
        mx = mx.max(p);
    }
    (sum, mx)
}

/// How one bar reads the power spectrum. Resolved once per sample rate.
#[derive(Clone, Copy)]
enum Band {
    /// Band starts above the spectrum: output 0.
    Zero,
    /// Interpolation point falls on/after the last bin: use that bin.
    Point(usize),
    /// Narrow band: linear interpolation of *magnitudes* at the center.
    Interp { i0: usize, frac: f32 },
    /// Wide band: RMS blended with peak over bins [lo, hi).
    Range { lo: usize, hi: usize },
}

/// Precomputed band -> bin mapping, rebuilt only when the negotiated sample
/// rate changes. Works on the *power* spectrum (re^2 + im^2) so no per-bin
/// sqrt is needed, and records how many leading bins are referenced so the
/// rest are never computed.
struct BandMap {
    bands: Vec<Band>,
    needed_bins: usize,
}

impl BandMap {
    /// `half` = number of usable spectrum bins (fft_size / 2).
    fn build(edges: &[f32], bin_hz: f32, half: usize) -> Self {
        let num_bars = edges.len() - 1;
        let mut bands = Vec::with_capacity(num_bars);
        let mut needed = 0usize;

        for i in 0..num_bars {
            let f_lo = edges[i];
            let f_hi = edges[i + 1];

            let bin_lo = (f_lo / bin_hz).floor() as usize;
            let bin_hi = ((f_hi / bin_hz).ceil() as usize).min(half);

            if bin_lo >= half {
                bands.push(Band::Zero);
                continue;
            }

            if bin_hi.saturating_sub(bin_lo) <= 2 {
                // Narrow band: interpolate at the geometric-mean center.
                let f_center = (f_lo * f_hi).sqrt();
                let pos = (f_center / bin_hz).max(0.0);
                let i0 = pos.floor() as usize;
                if i0 + 1 >= half {
                    bands.push(Band::Point(half - 1));
                    needed = needed.max(half);
                } else {
                    bands.push(Band::Interp { i0, frac: pos - i0 as f32 });
                    needed = needed.max(i0 + 2);
                }
            } else {
                bands.push(Band::Range { lo: bin_lo, hi: bin_hi });
                needed = needed.max(bin_hi);
            }
        }

        Self { bands, needed_bins: needed.min(half) }
    }

    /// Fills `out` (one value per bar) from the power spectrum and returns
    /// the frame maximum (needed by the normalizer's global reference).
    fn aggregate(&self, power: &[f32], out: &mut [f32]) -> f32 {
        let mut frame_max = 0.0f32;
        for (o, band) in out.iter_mut().zip(&self.bands) {
            let v = match *band {
                Band::Zero => 0.0,
                Band::Point(i) => power[i].sqrt(),
                Band::Interp { i0, frac } => {
                    let a = power[i0].sqrt();
                    let b = power[i0 + 1].sqrt();
                    a + (b - a) * frac
                }
                Band::Range { lo, hi } => {
                    let (sum, mx) = sum_max_simd(&power[lo..hi]);
                    let rms = (sum / (hi - lo) as f32).sqrt();
                    rms * (1.0 - PEAK_MIX) + mx.sqrt() * PEAK_MIX
                }
            };
            *o = v;
            frame_max = frame_max.max(v);
        }
        frame_max
    }
}

// ---------------------------------------------------------------------
// Normalization -> gravity fall, fused into one pass
// ---------------------------------------------------------------------
//
// Normalization works in the natural-log domain, which turns
//   reference = global^(1-b) * band^b ; db = 20*log10(v/reference)
// into multiply-adds plus a single ln() per bar. max(x*decay, v) becomes
// max(ln x + ln decay, ln v) because ln is monotonic.
//
// Fall uses a gravity model: velocity += gravity; value -= velocity; if it
// overshoots the target, snap to the target and zero the velocity. Gravity
// grows with frequency (RELEASE_HIGH_BOOST) and with the bar's current
// loudness (GRAVITY_DB_SCALE). Attack is instant (assignment).
//
// The frame maximum (needed globally) comes from `BandMap::aggregate`, so
// only one pass over the bars remains here.
struct BarPipeline {
    band_log_max: Vec<f32>,
    log_running_max: f32,
    value: Vec<f32>,
    velocity: Vec<f32>,
    base_gravity: Vec<f32>,
    bar_max: f32,
    inv_bar_max: f32,
}

impl BarPipeline {
    fn new(num_bars: usize, bar_max: f32) -> Self {
        let n = num_bars.max(1);
        let base_gravity = (0..num_bars)
            .map(|i| {
                let t = i as f32 / (n as f32 - 1.0).max(1.0);
                (RELEASE * (1.0 + RELEASE_HIGH_BOOST * t)).max(0.0)
            })
            .collect();
        let bar_max = bar_max.max(1e-6);
        Self {
            band_log_max: vec![LN_FLOOR_INIT; num_bars],
            log_running_max: LN_FLOOR_INIT,
            value: vec![0.001; num_bars],
            velocity: vec![0.0; num_bars],
            base_gravity,
            bar_max,
            inv_bar_max: 1.0 / bar_max,
        }
    }

    /// `bars` holds the aggregated raw band values and `frame_max` their
    /// maximum; the smoothed output ends up in `self.value`.
    fn process(&mut self, bars: &[f32], frame_max: f32) {
        let n = bars.len();

        self.log_running_max =
            (self.log_running_max + LN_DECAY).max(frame_max.max(1e-6).ln());
        let global_part = (1.0 - BAND_INDEPENDENCE) * self.log_running_max;

        let band_log_max = &mut self.band_log_max[..n];
        let value = &mut self.value[..n];
        let velocity = &mut self.velocity[..n];
        let base_gravity = &self.base_gravity[..n];
        let (bar_max, inv_bar_max) = (self.bar_max, self.inv_bar_max);

        for i in 0..n {
            let lv = bars[i].max(1e-8).ln();
            // Band peak tracking floors the value at 1e-6 (branchless:
            // equivalent to `if v > 1e-6 { lv } else { LN_1E6 }`).
            let bl = (band_log_max[i] + LN_DECAY).max(lv.max(LN_1E6));
            band_log_max[i] = bl;

            let reference = global_part + BAND_INDEPENDENCE * bl;
            let norm = ((lv - reference) * LN_TO_NORM + 1.0).clamp(0.0, 1.0);
            let target = (norm * bar_max).max(0.001).min(bar_max);

            let s = value[i];
            if target >= s {
                // Instant attack; fall velocity restarts from rest.
                value[i] = target;
                velocity[i] = 0.0;
            } else {
                let loudness = (s * inv_bar_max).clamp(0.0, 1.0);
                let gravity = base_gravity[i] * (1.0 + GRAVITY_DB_SCALE * loudness);
                velocity[i] += gravity;
                let mut nv = s - velocity[i];
                if nv <= target {
                    // Landed.
                    nv = target;
                    velocity[i] = 0.0;
                }
                value[i] = nv;
            }
        }
    }
}

// ---------------------------------------------------------------------
// main
// ---------------------------------------------------------------------

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.fft_size < 2 || !args.fft_size.is_power_of_two() {
        eprintln!("--fft-size must be a power of two >= 2 (e.g. 1024, 2048, 4096, 8192)");
        std::process::exit(1);
    }
    if args.num_bars == 0 {
        eprintln!("--num-bars must be at least 1");
        std::process::exit(1);
    }

    let fft_size = args.fft_size;
    let half = fft_size / 2;

    // Ring holds >= 8 FFT windows (and at least 64Ki samples, rounded up to
    // a power of two) so the reader is never lapped in practice.
    let shared = Arc::new(SharedAudio::new((fft_size * 8).max(1 << 16)));
    let pause = Arc::new(PauseControl::new());

    spawn_signal_listener(Arc::clone(&pause));

    {
        let shared = Arc::clone(&shared);
        let pause = Arc::clone(&pause);
        let sink_target = args.sink.clone();

        thread::spawn(move || {
            if let Err(e) = run_pipewire_capture(sink_target, shared, pause) {
                eprintln!("pipewire capture error: {e}");
                std::process::exit(1);
            }
        });
    }

    // Real-to-complex FFT of exactly fft_size points (no zero-padding).
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_size);

    // Hann window.
    let window: Vec<f32> = (0..fft_size)
        .map(|i| {
            0.5 - 0.5 * ((2.0 * std::f32::consts::PI * i as f32) / (fft_size as f32 - 1.0)).cos()
        })
        .collect();

    let band_edges = log_band_edges(args.num_bars);
    let mut pipeline = BarPipeline::new(args.num_bars, args.bar_max);

    // Band mapping depends on the sample rate; rebuilt lazily on change.
    let mut cached_rate: u32 = 0;
    let mut band_map = BandMap::build(&band_edges, 1.0, half); // placeholder

    let stdout = io::stdout();
    let mut writer = stdout.lock();

    let frame_interval = Duration::from_secs_f64(1.0 / args.fps);

    // All per-frame buffers, allocated exactly once.
    let mut fft_in = r2c.make_input_vec(); // len = fft_size
    let mut fft_out = r2c.make_output_vec(); // len = fft_size / 2 + 1
    let mut fft_scratch = r2c.make_scratch_vec();
    let mut power = vec![0.0f32; half];
    let mut bars = vec![0.0f32; args.num_bars];
    let mut line_buf = String::with_capacity(args.num_bars * 12);

    // Deadline-based pacing: sleep overshoot and compute time do not
    // accumulate into a lower effective fps.
    let mut next_frame = Instant::now();

    loop {
        if pause.block_while_paused() {
            next_frame = Instant::now();
        }

        // Snapshot + Hann window in one pass.
        if shared.latest_windowed_into(&mut fft_in, &window) {
            let rate = shared.sample_rate.load(Ordering::Relaxed);
            if rate != cached_rate {
                cached_rate = rate;
                band_map = BandMap::build(&band_edges, rate as f32 / fft_size as f32, half);
            }
            let n_bins = band_map.needed_bins;

            r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut fft_scratch)
                .expect("FFT buffer length mismatch");

            // Power spectrum, only for the bins some band actually reads.
            for (p, c) in power[..n_bins].iter_mut().zip(&fft_out) {
                *p = c.re * c.re + c.im * c.im;
            }

            let frame_max = band_map.aggregate(&power, &mut bars);
            pipeline.process(&bars, frame_max);

            write_frame_text(&mut writer, &mut line_buf, &pipeline.value)?;
        }

        next_frame += frame_interval;
        let now = Instant::now();
        if next_frame > now {
            thread::sleep(next_frame - now);
        } else if now - next_frame > frame_interval {
            // More than a frame behind (e.g. stdout stalled): resync
            // instead of firing a burst of catch-up frames.
            next_frame = now;
        }
    }
}

// ---------------------------------------------------------------------
// Output formatting (specialised for PRECISION = 4)
// ---------------------------------------------------------------------

const _: () = assert!(PRECISION == 4, "push_fixed is specialised for 4 decimals");
const SCALE: f64 = 10_000.0;

/// Equivalent to `{:.4}` for non-negative finite values below 1e11: the
/// f32 -> f64 multiply by 10^4 is exact, rounding is half-to-even like
/// core::fmt, and digits are written directly. Anything else falls back to
/// the standard formatter.
fn push_fixed(out: &mut String, v: f32) {
    let x = v as f64 * SCALE;
    if !(v >= 0.0) || !(x < 1e15) {
        let _ = write!(out, "{:.*}", PRECISION, v);
        return;
    }
    let n = round_half_even(x) as u64;
    push_u64(out, n / 10_000);
    out.push('.');
    let f = (n % 10_000) as u32;
    out.push((b'0' + (f / 1000) as u8) as char);
    out.push((b'0' + (f / 100 % 10) as u8) as char);
    out.push((b'0' + (f / 10 % 10) as u8) as char);
    out.push((b'0' + (f % 10) as u8) as char);
}

#[inline]
fn round_half_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if f % 2.0 == 0.0 {
        f
    } else {
        f + 1.0
    }
}

#[inline]
fn push_u64(out: &mut String, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.push_str(std::str::from_utf8(&tmp[i..]).unwrap_or("0"));
}

/// Writes one CSV line of bar values with a single write, reusing
/// `line_buf`. The flush guarantees Quickshell sees the frame immediately.
fn write_frame_text<W: Write>(
    writer: &mut W,
    line_buf: &mut String,
    bars: &[f32],
) -> io::Result<()> {
    line_buf.clear();
    for (i, &v) in bars.iter().enumerate() {
        if i > 0 {
            line_buf.push(',');
        }
        push_fixed(line_buf, v);
    }
    line_buf.push('\n');
    writer.write_all(line_buf.as_bytes())?;
    writer.flush()
}

// ---------------------------------------------------------------------
// PipeWire capture
// ---------------------------------------------------------------------

fn run_pipewire_capture(
    sink_target: String,
    shared: Arc<SharedAudio>,
    pause: Arc<PauseControl>,
) -> Result<(), pw::Error> {
    pw::init();

    let mainloop = pw::main_loop::MainLoop::new(None)?;
    let context = pw::context::Context::new(&mainloop)?;
    let core = context.connect(None)?;

    let user_data = StreamUserData {
        format: Default::default(),
        shared: Arc::clone(&shared),
        pause,
        channels: 2,
        mono: Vec::with_capacity(16384),
    };

    // Users typically type PulseAudio-style "xxx.monitor" names, but
    // PipeWire's native node name has no ".monitor" suffix. Strip it.
    let sink_node_name = sink_target
        .strip_suffix(".monitor")
        .unwrap_or(&sink_target)
        .to_string();

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Music",
        // MEDIA_CLASS tells wireplumber this is an audio-output capture
        // stream; without it target.object hints are often ignored and
        // the process callback only ever sees silence.
        *pw::keys::MEDIA_CLASS => "Stream/Input/Audio",
        "target.object" => sink_node_name.as_str(),
        "node.target" => sink_node_name.as_str(),
        // Capture the sink's monitor output, not a regular mic source.
        "stream.capture.sink" => "true",
    };

    let stream = pw::stream::Stream::new(&core, "pw-visualizer-capture", props)?;

    let _listener = stream
        .add_local_listener_with_user_data(user_data)
        .state_changed(|_stream, _user_data, old, new| {
            eprintln!("[pipewire] stream state changed: {:?} -> {:?}", old, new);
        })
        .param_changed(|_stream, user_data, id, param| {
            let Some(param) = param else { return };
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }

            let (media_type, media_subtype) = match spa::param::format_utils::parse_format(param) {
                Ok(v) => v,
                Err(_) => return,
            };

            if media_type != spa::param::format::MediaType::Audio
                || media_subtype != spa::param::format::MediaSubtype::Raw
            {
                return;
            }

            if user_data.format.parse(param).is_err() {
                eprintln!("[pipewire] failed to parse AudioInfoRaw from param");
                return;
            }

            let rate = user_data.format.rate();
            if rate > 0 {
                user_data.shared.sample_rate.store(rate, Ordering::Relaxed);
            }
            user_data.channels = (user_data.format.channels() as usize).max(1);

            eprintln!(
                "capturing: rate={} channels={}",
                user_data.format.rate(),
                user_data.format.channels()
            );
        })
        .process(|stream, user_data| {
            let Some(mut buffer) = stream.dequeue_buffer() else { return };

            // While paused, return the buffer untouched and skip the work.
            if user_data.pause.is_paused() {
                return;
            }

            let datas = buffer.datas_mut();
            let Some(data) = datas.first_mut() else { return };

            let chunk_size = data.chunk().size() as usize;
            let Some(samples) = data.data() else { return };

            let n_channels = user_data.channels.max(1);
            let frame_bytes = n_channels * std::mem::size_of::<f32>();
            let usable = chunk_size.min(samples.len());
            let n_frames = usable / frame_bytes;
            let inv_ch = 1.0 / n_channels as f32;

            // Downmix into the reusable scratch Vec: no allocation once it
            // has grown to the largest chunk, no per-sample bounds checks.
            user_data.mono.clear();
            user_data.mono.extend(
                samples[..n_frames * frame_bytes]
                    .chunks_exact(frame_bytes)
                    .map(|frame| {
                        frame
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                            .sum::<f32>()
                            * inv_ch
                    }),
            );

            user_data.shared.push_samples(&user_data.mono);
        })
        .register()?;

    let mut audio_info = AudioInfoRaw::new();
    audio_info.set_format(AudioFormat::F32LE);

    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: spa::param::ParamType::EnumFormat.as_raw(),
        properties: audio_info.into(),
    };

    let values: Vec<u8> = spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .unwrap()
    .0
    .into_inner();

    let mut params = [Pod::from_bytes(&values).unwrap()];

    stream.connect(
        spa::utils::Direction::Input,
        None,
        StreamFlags::AUTOCONNECT | StreamFlags::MAP_BUFFERS | StreamFlags::RT_PROCESS,
        &mut params,
    )?;

    mainloop.run();

    Ok(())
}

// ---------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_fmt_matches_std() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut vals = vec![0.001f32, 1.0, 0.5, 2.5, 0.00005, 0.99995, 123.456, 281.0, 280.99997];
        for _ in 0..200_000 {
            vals.push((next() >> 40) as f32 / (1u64 << 24) as f32 * 300.0);
        }
        for v in vals {
            let mut a = String::new();
            push_fixed(&mut a, v);
            assert_eq!(a, format!("{:.4}", v), "v={v}");
        }
    }

    #[test]
    fn ring_returns_latest_window() {
        let r = SharedAudio::new(1 << 12);
        let data: Vec<f32> = (0..10000).map(|i| i as f32).collect();
        for c in data.chunks(777) {
            r.push_samples(c);
        }
        let ones = vec![1.0f32; 1024];
        let mut out = vec![0.0f32; 1024];
        assert!(r.latest_windowed_into(&mut out, &ones));
        assert_eq!(out[..], data[10000 - 1024..]);
        let half = vec![0.5f32; 1024];
        assert!(r.latest_windowed_into(&mut out, &half));
        assert_eq!(out[5], data[10000 - 1024 + 5] * 0.5);
        let big_w = vec![1.0f32; 20000];
        let mut big = vec![0.0f32; 20000];
        assert!(!r.latest_windowed_into(&mut big, &big_w));
    }

    #[test]
    fn simd_sum_max_matches_scalar() {
        for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 100, 1000, 3073] {
            let v: Vec<f32> = (0..len).map(|i| ((i * 7919 % 1013) as f32 / 1013.0).powi(2)).collect();
            let (s, m) = sum_max_simd(&v);
            let rs: f32 = v.iter().sum();
            let rm = v.iter().copied().fold(0.0f32, f32::max);
            assert!((s - rs).abs() <= 1e-4 * rs.max(1.0), "len={len} sum {s} vs {rs}");
            assert_eq!(m, rm, "len={len}");
        }
    }
}
