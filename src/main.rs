//! nix-visualizer
//!
//! PipeWire sink capture -> 8192-point real FFT -> log-spaced bands ->
//! log-domain normalization -> gravity fall -> one CSV line per frame on stdout.
//!
//! Signals: SIGUSR2 pauses, SIGUSR1 resumes.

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
// Constants
// ---------------------------------------------------------------------

const FFT_SIZE: usize = 8192;
const HALF: usize = FFT_SIZE / 2;
/// Ring capacity in samples (power of two).
const RING_CAP: usize = FFT_SIZE * 8;
const _: () = assert!(RING_CAP.is_power_of_two());
const DEFAULT_RATE: u32 = 48000;

const MIN_FREQ: f32 = 20.0;
const MAX_FREQ: f32 = 20000.0;
/// Band allocation warp (>1.0 gives more bars to high frequencies).
const FREQ_WARP: f32 = 1.2;
/// Peak share blended into RMS for wide bands.
const PEAK_MIX: f32 = 0.5;
/// Dynamic range in dB below the running peak.
const DYNAMIC_RANGE_DB: f32 = 36.0;
const RELEASE: f32 = 0.75;
const RELEASE_HIGH_BOOST: f32 = 0.25;
const GRAVITY_DB_SCALE: f32 = 32.0;
/// 0 = global reference, 1 = per-band reference.
const BAND_INDEPENDENCE: f32 = 0.5;

const LN_1E6: f32 = -13.815_511; // ln(1e-6)
const LN_FLOOR_INIT: f32 = -6.907_755; // ln(1e-3)
const LN_DECAY: f32 = -0.005_012_542; // ln(0.995)
const DB_PER_LN: f32 = 8.685_89; // 20 / ln(10)
/// norm = (ln_v - ln_ref) * LN_TO_NORM + 1
const LN_TO_NORM: f32 = DB_PER_LN / DYNAMIC_RANGE_DB;

// ---------------------------------------------------------------------
// CLI args
// ---------------------------------------------------------------------

#[derive(Parser, Debug, Clone)]
#[command(about = "PipeWire audio visualizer -> log-band bars -> stdout text stream")]
struct Args {
    /// PipeWire sink node name; a trailing ".monitor" is stripped.
    #[arg(long)]
    sink: String,

    /// Number of output bars
    #[arg(long, default_value_t = 32)]
    num_bars: usize,

    /// Max value per bar, range [0.001, 1e6]
    #[arg(long, default_value_t = 1.0)]
    bar_max: f32,

    /// Output frame rate (lines per second)
    #[arg(long, default_value_t = 60.0)]
    fps: f64,
}

// ---------------------------------------------------------------------
// Pause control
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
        // Lock/unlock orders this store before a waiter's wait().
        drop(self.lock.lock().unwrap());
        self.cond.notify_all();
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Blocks while paused. Returns true if it blocked.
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
// Lock-free single-producer overwrite ring
//
//   writer: claimed = new_end; fence(Release); write slots;
//           published = new_end (Release)
//   reader: end = published (Acquire); copy [end-n, end); fence(Acquire);
//           accept only if claimed - (end-n) <= capacity
// ---------------------------------------------------------------------

struct SharedAudio {
    buf: Box<[AtomicU32]>,
    claimed: AtomicU64,
    published: AtomicU64,
    sample_rate: AtomicU32,
}

impl SharedAudio {
    const MASK: usize = RING_CAP - 1;

    fn new() -> Self {
        Self {
            buf: (0..RING_CAP).map(|_| AtomicU32::new(0)).collect(),
            claimed: AtomicU64::new(0),
            published: AtomicU64::new(0),
            sample_rate: AtomicU32::new(DEFAULT_RATE),
        }
    }

    /// Total samples published so far.
    #[inline]
    fn end(&self) -> u64 {
        self.published.load(Ordering::Relaxed)
    }

    /// Single-producer push (audio callback only).
    fn push_samples(&self, mut mono: &[f32]) {
        let mut w = self.published.load(Ordering::Relaxed);
        if mono.len() > RING_CAP {
            let skip = mono.len() - RING_CAP;
            mono = &mono[skip..];
            w += skip as u64;
        }
        let new_end = w + mono.len() as u64;
        self.claimed.store(new_end, Ordering::Relaxed);
        fence(Ordering::Release);
        for (i, &s) in mono.iter().enumerate() {
            self.buf[(w as usize + i) & Self::MASK].store(s.to_bits(), Ordering::Relaxed);
        }
        self.published.store(new_end, Ordering::Release);
    }

    /// Copies the latest `out.len()` samples multiplied by `window` into
    /// `out`. Returns false if too few samples exist or the writer lapped
    /// the reader on every retry.
    fn latest_windowed_into(&self, out: &mut [f32], window: &[f32]) -> bool {
        debug_assert_eq!(out.len(), window.len());
        let n = out.len() as u64;
        for _ in 0..4 {
            let end = self.published.load(Ordering::Acquire);
            if end < n {
                return false;
            }
            let start = end - n;
            let s = (start as usize) & Self::MASK;
            let first = (RING_CAP - s).min(out.len());
            let (out_a, out_b) = out.split_at_mut(first);
            let (win_a, win_b) = window.split_at(first);
            for ((o, x), &w) in out_a.iter_mut().zip(&self.buf[s..s + first]).zip(win_a) {
                *o = f32::from_bits(x.load(Ordering::Relaxed)) * w;
            }
            for ((o, x), &w) in out_b.iter_mut().zip(self.buf.iter()).zip(win_b) {
                *o = f32::from_bits(x.load(Ordering::Relaxed)) * w;
            }
            fence(Ordering::Acquire);
            if self.claimed.load(Ordering::Relaxed) - start <= RING_CAP as u64 {
                return true;
            }
        }
        false
    }
}

struct StreamUserData {
    format: AudioInfoRaw,
    shared: Arc<SharedAudio>,
    pause: Arc<PauseControl>,
    channels: usize,
    mono: Vec<f32>,
}

// ---------------------------------------------------------------------
// Band mapping
// ---------------------------------------------------------------------

/// FREQ edges for `num_bars` log-spaced bands.
fn log_band_edges(num_bars: usize) -> Vec<f32> {
    let ln_ratio = (MAX_FREQ / MIN_FREQ).ln();
    (0..=num_bars)
        .map(|i| {
            let t = i as f32 / num_bars as f32;
            let ft = 1.0 - (1.0 - t).powf(FREQ_WARP);
            MIN_FREQ * (ln_ratio * ft).exp()
        })
        .collect()
}

/// Sum and max of a non-negative slice.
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

#[derive(Clone, Copy)]
enum Band {
    /// Band starts above the spectrum.
    Zero,
    /// Last bin.
    Point(usize),
    /// Linear interpolation of magnitudes between bins i0 and i0+1.
    Interp { i0: usize, frac: f32 },
    /// RMS blended with peak over bins [lo, hi).
    Range { lo: usize, hi: usize },
}

struct BandMap {
    bands: Vec<Band>,
    /// Leading power-spectrum bins referenced by any band.
    needed_bins: usize,
}

impl BandMap {
    fn build(edges: &[f32], bin_hz: f32) -> Self {
        let num_bars = edges.len() - 1;
        let mut bands = Vec::with_capacity(num_bars);
        let mut needed = 0usize;

        for i in 0..num_bars {
            let f_lo = edges[i];
            let f_hi = edges[i + 1];

            let bin_lo = (f_lo / bin_hz).floor() as usize;
            let bin_hi = ((f_hi / bin_hz).ceil() as usize).min(HALF);

            if bin_lo >= HALF {
                bands.push(Band::Zero);
                continue;
            }

            if bin_hi.saturating_sub(bin_lo) <= 2 {
                let pos = (f_lo * f_hi).sqrt() / bin_hz;
                let i0 = pos.floor() as usize;
                if i0 + 1 >= HALF {
                    bands.push(Band::Point(HALF - 1));
                    needed = HALF;
                } else {
                    bands.push(Band::Interp { i0, frac: pos - i0 as f32 });
                    needed = needed.max(i0 + 2);
                }
            } else {
                bands.push(Band::Range { lo: bin_lo, hi: bin_hi });
                needed = needed.max(bin_hi);
            }
        }

        Self { bands, needed_bins: needed.min(HALF) }
    }

    /// Fills `out` from the power spectrum; returns the maximum value.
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
// Normalization + gravity fall
//
// Invariant: value[i] is always in [0.001, bar_max] (requires
// bar_max >= 0.001).
// ---------------------------------------------------------------------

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
        let denom = (num_bars as f32 - 1.0).max(1.0);
        let base_gravity = (0..num_bars)
            .map(|i| RELEASE * (1.0 + RELEASE_HIGH_BOOST * (i as f32 / denom)))
            .collect();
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
            let bl = (band_log_max[i] + LN_DECAY).max(lv.max(LN_1E6));
            band_log_max[i] = bl;

            let reference = global_part + BAND_INDEPENDENCE * bl;
            let norm = ((lv - reference) * LN_TO_NORM + 1.0).clamp(0.0, 1.0);
            let target = (norm * bar_max).max(0.001);

            let s = value[i];
            if target >= s {
                value[i] = target;
                velocity[i] = 0.0;
            } else {
                let gravity = base_gravity[i] * (1.0 + GRAVITY_DB_SCALE * s * inv_bar_max);
                velocity[i] += gravity;
                let nv = s - velocity[i];
                if nv <= target {
                    value[i] = target;
                    velocity[i] = 0.0;
                } else {
                    value[i] = nv;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------
// Output formatting: 4 decimals, round half up
// ---------------------------------------------------------------------

fn push_fixed(out: &mut Vec<u8>, v: f32) {
    let n = (v as f64 * 10_000.0 + 0.5) as u64;
    push_u64(out, n / 10_000);
    out.push(b'.');
    let f = (n % 10_000) as u32;
    out.push(b'0' + (f / 1000) as u8);
    out.push(b'0' + (f / 100 % 10) as u8);
    out.push(b'0' + (f / 10 % 10) as u8);
    out.push(b'0' + (f % 10) as u8);
}

#[inline]
fn push_u64(out: &mut Vec<u8>, mut n: u64) {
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
    out.extend_from_slice(&tmp[i..]);
}

fn build_line(line: &mut Vec<u8>, bars: &[f32]) {
    line.clear();
    for (i, &v) in bars.iter().enumerate() {
        if i > 0 {
            line.push(b',');
        }
        push_fixed(line, v);
    }
    line.push(b'\n');
}

// ---------------------------------------------------------------------
// main
// ---------------------------------------------------------------------

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.num_bars == 0 {
        eprintln!("--num-bars must be at least 1");
        std::process::exit(1);
    }
    if !(0.001..=1e6).contains(&args.bar_max) {
        eprintln!("--bar-max must be within [0.001, 1e6]");
        std::process::exit(1);
    }
    if !(args.fps.is_finite() && args.fps > 0.0) {
        eprintln!("--fps must be a positive number");
        std::process::exit(1);
    }

    let shared = Arc::new(SharedAudio::new());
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

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(FFT_SIZE);

    let window: Vec<f32> = (0..FFT_SIZE)
        .map(|i| {
            0.5 - 0.5 * ((2.0 * std::f32::consts::PI * i as f32) / (FFT_SIZE as f32 - 1.0)).cos()
        })
        .collect();

    let band_edges = log_band_edges(args.num_bars);
    let mut pipeline = BarPipeline::new(args.num_bars, args.bar_max);

    let mut cached_rate = DEFAULT_RATE;
    let mut band_map = BandMap::build(&band_edges, cached_rate as f32 / FFT_SIZE as f32);

    let stdout = io::stdout();
    let mut writer = stdout.lock();

    let frame_interval = Duration::from_secs_f64(1.0 / args.fps);

    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();
    let mut fft_scratch = r2c.make_scratch_vec();
    let mut power = vec![0.0f32; HALF];
    let mut bars = vec![0.0f32; args.num_bars];
    let mut line = Vec::with_capacity(args.num_bars * 12);
    let mut last_line = Vec::with_capacity(args.num_bars * 12);

    let mut last_end = 0u64;
    let mut frame_max = 0.0f32;
    let mut have_bars = false;

    let mut next_frame = Instant::now();

    loop {
        if pause.block_while_paused() {
            next_frame = Instant::now();
        }

        // Spectrum is recomputed only when new samples arrived.
        let end = shared.end();
        if end != last_end && shared.latest_windowed_into(&mut fft_in, &window) {
            last_end = end;
            have_bars = true;

            if fft_in.iter().all(|&x| x == 0.0) {
                bars.fill(0.0);
                frame_max = 0.0;
            } else {
                let rate = shared.sample_rate.load(Ordering::Relaxed);
                if rate != cached_rate {
                    cached_rate = rate;
                    band_map = BandMap::build(&band_edges, rate as f32 / FFT_SIZE as f32);
                }
                let n_bins = band_map.needed_bins;

                r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut fft_scratch)
                    .expect("FFT buffer length mismatch");

                for (p, c) in power[..n_bins].iter_mut().zip(&fft_out) {
                    *p = c.re * c.re + c.im * c.im;
                }

                frame_max = band_map.aggregate(&power, &mut bars);
            }
        }

        if have_bars {
            pipeline.process(&bars, frame_max);
            build_line(&mut line, &pipeline.value);
            // Identical consecutive lines are not rewritten.
            if line != last_line {
                writer.write_all(&line)?;
                writer.flush()?;
                std::mem::swap(&mut line, &mut last_line);
            }
        }

        next_frame += frame_interval;
        let now = Instant::now();
        if next_frame > now {
            thread::sleep(next_frame - now);
        } else if now - next_frame > frame_interval {
            next_frame = now;
        }
    }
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

    let mainloop = pw::main_loop::MainLoopRc::new(None)?;
    let context = pw::context::ContextRc::new(&mainloop, None)?;
    let core = context.connect_rc(None)?;

    let user_data = StreamUserData {
        format: Default::default(),
        shared: Arc::clone(&shared),
        pause,
        channels: 2,
        mono: Vec::with_capacity(16384),
    };

    let sink_node_name = sink_target
        .strip_suffix(".monitor")
        .unwrap_or(&sink_target)
        .to_string();

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Music",
        *pw::keys::MEDIA_CLASS => "Stream/Input/Audio",
        "target.object" => sink_node_name.as_str(),
        "node.target" => sink_node_name.as_str(),
        "stream.capture.sink" => "true",
    };

    let stream = pw::stream::StreamBox::new(&core, "pw-visualizer-capture", props)?;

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

            if user_data.pause.is_paused() {
                return;
            }

            let datas = buffer.datas_mut();
            let Some(data) = datas.first_mut() else { return };

            let chunk_size = data.chunk().size() as usize;
            let Some(samples) = data.data() else { return };

            let n_channels = user_data.channels;
            let frame_bytes = n_channels * std::mem::size_of::<f32>();
            let usable = chunk_size.min(samples.len());
            let n_frames = usable / frame_bytes;
            let inv_ch = 1.0 / n_channels as f32;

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
    fn fixed_fmt_within_half_ulp_of_4_decimals() {
        for &v in &[0.001f32, 1.0, 0.5, 2.5, 0.99995, 123.456, 281.0, 999_999.0] {
            let mut a = Vec::new();
            push_fixed(&mut a, v);
            let got: f64 = std::str::from_utf8(&a).unwrap().parse().unwrap();
            assert!((got - v as f64).abs() <= 0.00005 + 1e-9, "v={v} got={got}");
            assert_eq!(a.iter().filter(|&&c| c == b'.').count(), 1);
        }
    }

    #[test]
    fn ring_returns_latest_window() {
        let r = SharedAudio::new();
        let data: Vec<f32> = (0..200_000).map(|i| i as f32).collect();
        for c in data.chunks(777) {
            r.push_samples(c);
        }
        let ones = vec![1.0f32; 1024];
        let mut out = vec![0.0f32; 1024];
        assert!(r.latest_windowed_into(&mut out, &ones));
        assert_eq!(out[..], data[200_000 - 1024..]);
        let half = vec![0.5f32; 1024];
        assert!(r.latest_windowed_into(&mut out, &half));
        assert_eq!(out[5], data[200_000 - 1024 + 5] * 0.5);
        let big_w = vec![1.0f32; 100_000];
        let mut big = vec![0.0f32; 100_000];
        assert!(!r.latest_windowed_into(&mut big, &big_w));
    }

    #[test]
    fn ring_chunk_larger_than_capacity_keeps_tail() {
        let r = SharedAudio::new();
        let data: Vec<f32> = (0..100_000).map(|i| i as f32).collect();
        r.push_samples(&data);
        let ones = vec![1.0f32; 1024];
        let mut out = vec![0.0f32; 1024];
        assert!(r.latest_windowed_into(&mut out, &ones));
        assert_eq!(out[..], data[100_000 - 1024..]);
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
