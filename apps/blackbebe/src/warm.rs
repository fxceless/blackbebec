//! `blackbebe warm`: every shader of the title translated and every host
//! pipeline made ahead of a run (`known_pipelines`), under the settings the
//! run will have, in processes of their own: a translation or a compiler that
//! crashes or hangs costs that one shader or pipeline.
//!
//! What a run reuses, and so what is filled here:
//! 1. the translations (`shaders\`): each distinct shader once, on every
//!    core, before any pipeline asks for it;
//! 2. the kept order of static samplers (`static-samplers.txt`): every
//!    sampler of every pipeline is listed by this one process before the
//!    processes that make pipelines start; they only read it;
//! 3. the driver's own cache on disk: filled by the processes that make the
//!    pipelines, one pipeline at a time each, as many processes as cores;
//! 4. the pipeline library (`host-pipelines.bin`), which a run loads the
//!    pipelines without static samplers from: stored at the end by one
//!    process, as a run stores them, with the driver's cache answering for
//!    what the others compiled.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use blackbebe_hle::known_pipelines as known;

/// A shader or pipeline that takes longer is taken for one the translator
/// or the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

/// Shaders a process translates before another takes its place.
const SHADERS_AT_ONCE: usize = 48;

/// The library is written this often while it is filled.
const SAVE_EVERY: Duration = Duration::from_secs(60);

#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Warm {
    /// Processes at once (default: every logical core).
    #[arg(long)]
    jobs: Option<usize>,
    /// At most this many pipelines.
    #[arg(long)]
    limit: Option<usize>,
    /// Those made before too.
    #[arg(long)]
    again: bool,
    /// Only the pipelines earlier runs drew with.
    #[arg(long)]
    used: bool,
    /// Pipelines a process makes before another takes its place: the
    /// compiler's and the translations' memory goes with it.
    #[arg(long, default_value_t = 40)]
    at_once: usize,
    /// Leave the pipeline library as it is: what is made is kept by the
    /// driver's own cache alone.
    #[arg(long)]
    no_library: bool,
    /// Make nothing new: the pipelines made before are asked for once more
    /// by one fresh process, as a run asks, and counted: loaded from the
    /// library, made again (and how long that took), translations found.
    #[arg(long)]
    verify: bool,
    /// Stop, to go on later, as soon as this file exists.
    #[arg(long)]
    stop_file: Option<PathBuf>,
    /// Stop when less memory than this is free on the PC, in megabytes. No
    /// further process is started while less than this and 5 GB more is
    /// free (the compiler takes up to 0.7 GB a process for the big compute
    /// programs).
    #[arg(long, default_value_t = 3072)]
    min_free_mb: u64,
    /// (What the processes it starts are given.)
    #[arg(long, hide = true)]
    these: Option<String>,
    #[arg(long, hide = true)]
    phase: Option<String>,
    /// The options of the `play` the pipelines are made for.
    #[command(flatten)]
    play: crate::play::Play,
}

/// Set when the work is to stop ([`Warm::stop_file`], too little memory).
static STOP: AtomicBool = AtomicBool::new(false);

/// The megabytes that must be free for another process to be started beside
/// those running ([`RUNNING`]), and how often one waited for that.
static ROOM_MB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RUNNING: AtomicUsize = AtomicUsize::new(0);
static WAITED: AtomicUsize = AtomicUsize::new(0);

/// Waits until there is memory for one more process (or none is running).
fn room() {
    let mut waited = false;
    while !stopped() && RUNNING.load(Ordering::Relaxed) > 0 {
        let free = known::free_ram_mb();
        if free == 0 || free >= ROOM_MB.load(Ordering::Relaxed) {
            break;
        }
        if !std::mem::replace(&mut waited, true) && WAITED.fetch_add(1, Ordering::Relaxed) == 0 {
            println!("{free} MB of memory free: no further process is started until more is (said once)");
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn stopped() -> bool {
    STOP.load(Ordering::Relaxed)
}

/// Before anything else: the settings of the run into the environment (not
/// in a process started by this one, which has them from it).
pub(crate) fn prepare(o: &Warm) -> Result<Option<BTreeMap<String, String>>> {
    match o.these {
        Some(_) => Ok(None),
        None => crate::play::settings_into_environment(&o.play).map(Some),
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn append(path: &Path) -> Result<Mutex<std::fs::File>> {
    let file = std::fs::OpenOptions::new().create(true).append(true).open(path);
    Ok(Mutex::new(file.with_context(|| format!("opening {}", path.display()))?))
}

/// What a process tells of its work, a line each.
enum Told {
    /// It begins this one.
    At,
    /// This one is done: milliseconds in all and for the translations,
    /// whether there is one, and how (`known::Came::how`).
    Made(usize, f64, f64, bool, char),
    /// The library is in its file with all that was told so far.
    Saved,
    /// At its end: its counts (added up in [`Times`]).
    Counts,
}

/// The times of one kind of work.
#[derive(Default)]
struct Times {
    ms: Vec<f64>,
    translate_ms: f64,
    how: BTreeMap<char, usize>,
    /// Processes started, and the seconds each took to its first word.
    started: usize,
    starting_s: f64,
    /// Processes that ended badly.
    crashed: usize,
    counts: [u64; 5],
}

impl Times {
    fn add(&mut self, ms: f64, translate_ms: f64, how: char) {
        self.ms.push(ms);
        self.translate_ms += translate_ms;
        *self.how.entry(how).or_default() += 1;
    }

    fn report(mut self, what: &str, seconds: f64, jobs: usize) {
        self.ms.sort_by(f64::total_cmp);
        let at = |q: f64| self.ms.get((self.ms.len() as f64 * q) as usize).copied().unwrap_or(0.0);
        let sum = self.ms.iter().sum::<f64>() / 1e3;
        let how: Vec<String> = self.how.iter().map(|(k, n)| format!("{k}={n}")).collect();
        println!(
            "{what}: {} in {seconds:.0} s ({:.1} a second, {jobs} at once); {}; ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}; \
             summed {sum:.0} s of which translations {:.0} s; {} processes took {:.0} s to start, {} ended badly",
            self.ms.len(),
            self.ms.len() as f64 / seconds.max(0.001),
            how.join(" "),
            at(0.5),
            at(0.9),
            at(0.99),
            self.ms.last().copied().unwrap_or(0.0),
            self.translate_ms / 1e3,
            self.started,
            self.starting_s,
            self.crashed,
        );
        let [library, loaded, made, hits, misses] = self.counts;
        if hits + misses + loaded + made > 0 {
            println!(
                "{what}: the processes found {hits} translations in the cache and translated {misses}; \
                 loaded {loaded} pipelines from the library and made {made} (library file as opened: {library} bytes)"
            );
        }
    }
}

pub fn run(o: &Warm, settings: Option<BTreeMap<String, String>>) -> Result<()> {
    let cfg = blackbebe_core::Config::load()?;
    let shaders_dir = cfg.cache_subdir("shaders")?;
    let dir = shaders_dir.with_file_name("pipelines");
    if let Some(these) = &o.these {
        return work(&dir, shaders_dir, these, o.phase.as_deref().unwrap_or("pipelines"), o.jobs.unwrap_or(1));
    }
    let began = Instant::now();
    // This process lists the static samplers; the others only read them.
    known::use_caches(shaders_dir, dir.clone(), false);
    let fingerprint = known::fingerprint();
    // The driver keeps what it compiled under the path of the program that
    // asked (measured: the same program in another folder, or under another
    // name, compiles every pipeline again; a changed program at the same path
    // does not). So "made before" holds for this program's path alone; what
    // the library holds is anyone's.
    let program = std::env::current_exe().context("this program's own path")?;
    let made_by = format!(
        "{fingerprint}@{}",
        &blake3::hash(program.to_string_lossy().to_lowercase().as_bytes()).to_hex()[..8]
    );
    if let Some(s) = &settings {
        let line: Vec<String> =
            s.iter().filter(|(k, _)| !k.starts_with("BLACKBEBE_MENU_")).map(|(k, v)| format!("{k}={v}")).collect();
        println!("made under the settings of `play` with these options: {}", line.join(" "));
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = o.jobs.unwrap_or(cores).max(1);

    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let bad_shaders_file = dir.join("warm-bad-shaders.txt");
    let stored_file = dir.join("warm-stored.txt");
    let all = known::pipelines(&dir);
    // Made before by this program, under this translator, these settings and
    // this driver: the key and how (lines of an older `warm`, without the how, were made
    // under no kept order of samplers and are made again).
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let mut done: HashMap<&str, char> = HashMap::new();
    for line in listed.lines() {
        let mut words = line.split(' ');
        if let (Some(of), Some(key), Some(how)) = (words.next(), words.next(), words.next())
            && of == made_by
            && let Some(how) = how.chars().next()
        {
            done.insert(key, how);
        }
    }
    let stored = std::fs::read_to_string(&stored_file).unwrap_or_default();
    let stored: HashSet<&str> =
        stored.lines().filter_map(|l| l.split_once(' ')).filter(|(of, _)| *of == fingerprint).map(|(_, key)| key).collect();
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let bad_shaders = std::fs::read_to_string(&bad_shaders_file).unwrap_or_default();
    let mut bad_shaders: HashSet<String> = bad_shaders
        .lines()
        .filter_map(|l| {
            let mut words = l.split(' ');
            (words.next() == Some(fingerprint.as_str())).then(|| words.next().map(str::to_owned)).flatten()
        })
        .collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();

    // Stops the work when asked to, or when the PC runs out of memory.
    let stop_file = o.stop_file.clone();
    let min_free_mb = o.min_free_mb;
    ROOM_MB.store(min_free_mb + 5120, Ordering::Relaxed);
    std::thread::spawn(move || {
        loop {
            if stop_file.as_ref().is_some_and(|f| f.exists()) {
                println!("stopping: the stop file is there (run again to go on)");
                STOP.store(true, Ordering::Relaxed);
                return;
            }
            let free = known::free_ram_mb();
            if free != 0 && free < min_free_mb {
                println!("stopping: {free} MB of memory free, less than {min_free_mb} (run again to go on)");
                STOP.store(true, Ordering::Relaxed);
                return;
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    });

    if o.verify {
        let mut these: Vec<usize> = all
            .iter()
            .enumerate()
            .filter(|(_, p)| done.get(p.key.as_str()).is_some_and(|how| matches!(how, 'l' | 'm' | 's')))
            .filter(|(_, p)| !o.used || early.contains(p.key.as_str()))
            .map(|(n, _)| n)
            .collect();
        these.truncate(o.limit.unwrap_or(usize::MAX));
        println!("{} pipelines made before ({made_by}) asked for once more by one fresh process, {jobs} threads", these.len());
        let times = Mutex::new(Times::default());
        let again = Mutex::new((0usize, Vec::<f64>::new()));
        let ended = one_process(&dir, "verify", &these, jobs, &times, |n, ms, how| {
            let was = done.get(all[n].key.as_str()).copied().unwrap_or('?');
            // What the library should hold and did not, and what the
            // driver's cache had to answer for.
            let mut again = lock(&again);
            if how == 'm' || was == 'l' && how != 'l' {
                again.0 += 1;
            }
            if how == 's' {
                again.1.push(ms);
            }
        });
        let (not_loaded, mut driver) = again.into_inner().unwrap_or_else(|e| e.into_inner());
        driver.sort_by(f64::total_cmp);
        lock(&times).started = 1;
        times.into_inner().unwrap_or_else(|e| e.into_inner()).report("verify", began.elapsed().as_secs_f64(), jobs);
        println!(
            "verify: {not_loaded} pipelines without static samplers were not loaded from the library (made again); \
             {} with static samplers were made by the driver again, as a run makes them: {:.0} s summed, median {:.1} ms, most {:.0} ms, {} of them {SLOW_MS:.0} ms or longer",
            driver.len(),
            driver.iter().sum::<f64>() / 1e3,
            driver.get(driver.len() / 2).copied().unwrap_or(0.0),
            driver.last().copied().unwrap_or(0.0),
            driver.iter().filter(|ms| **ms >= SLOW_MS).count(),
        );
        if let Some(why) = ended {
            println!("verify: the process ended badly: {why}");
        }
        return Ok(());
    }

    // Those earlier runs drew with first; then by their shaders, so that a
    // process meets a shader's pipelines together and reads its translation
    // once.
    let mut todo: Vec<usize> = (0..all.len())
        .filter(|&n| {
            let key = all[n].key.as_str();
            (o.again || !done.contains_key(key)) && !bad.contains(key) && (!o.used || early.contains(key))
        })
        .collect();
    todo.sort_by_key(|&n| (!early.contains(all[n].key.as_str()), &all[n].shaders));
    todo.truncate(o.limit.unwrap_or(usize::MAX));
    println!(
        "{} pipelines known, {} made before by this program ({made_by}: translator and driver, then the program's path), {} bad; {} to make, {jobs} processes",
        all.len(),
        done.len(),
        bad.len(),
        todo.len()
    );

    // 1. Each shader those pipelines have, translated once.
    let shaders = known::shaders(&dir);
    let wanted: HashSet<&[u8; 32]> = todo.iter().flat_map(|&n| &all[n].shaders).collect();
    let missing: Vec<usize> = (0..shaders.len())
        .filter(|&i| {
            let s = &shaders[i];
            wanted.contains(&s.hash)
                && !s.translated
                && matches!(s.stage, "vertex" | "pixel" | "mesh" | "compute")
                && !bad_shaders.contains(&hex(&s.hash))
        })
        .collect();
    println!(
        "{} shaders known, {} of them in these pipelines; translations in the cache: {} of all; {} to translate, {} known not to translate",
        shaders.len(),
        wanted.len(),
        shaders.iter().filter(|s| s.translated).count(),
        missing.len(),
        bad_shaders.len()
    );
    if !missing.is_empty() && !stopped() {
        let phase = Instant::now();
        let bad_out = append(&bad_shaders_file)?;
        let newly_bad = Mutex::new(Vec::new());
        let times = Mutex::new(Times::default());
        let chunks: Vec<&[usize]> = missing.chunks(SHADERS_AT_ONCE).collect();
        spread(
            "shaders",
            jobs,
            &chunks,
            &times,
            |i, _, _, there, _| {
                if !there {
                    let _ = writeln!(lock(&bad_out), "{fingerprint} {} does not translate", hex(&shaders[i].hash));
                    lock(&newly_bad).push(hex(&shaders[i].hash));
                }
            },
            |i, why| {
                println!("shader {}: {why}", &hex(&shaders[i].hash)[..16]);
                let _ = writeln!(lock(&bad_out), "{fingerprint} {} {why}", hex(&shaders[i].hash));
                lock(&newly_bad).push(hex(&shaders[i].hash));
            },
            missing.len(),
            began,
        );
        bad_shaders.extend(newly_bad.into_inner().unwrap_or_else(|e| e.into_inner()));
        times.into_inner().unwrap_or_else(|e| e.into_inner()).report("shaders translated", phase.elapsed().as_secs_f64(), jobs);
    }

    // 2. Every static sampler in its place, before pipelines are made.
    if !stopped() {
        let phase = Instant::now();
        let skip: HashSet<[u8; 32]> = shaders.iter().filter(|s| bad_shaders.contains(&hex(&s.hash))).map(|s| s.hash).collect();
        let (before, now, with) = known::list_samplers(&dir, &skip);
        println!(
            "static samplers: {before} listed by the runs, {} new ones listed now, in {:.0} s; {with} pipelines have static samplers",
            now - before,
            phase.elapsed().as_secs_f64()
        );
    }

    // 3. The pipelines, a process a core, one pipeline at a time each.
    let made_now = Mutex::new(Vec::<(usize, char)>::new());
    // A pipeline with a shader that does not translate has no host pipeline
    // in a run either.
    let (todo, without): (Vec<usize>, Vec<usize>) =
        todo.iter().copied().partition(|&n| !all[n].shaders.iter().any(|h| bad_shaders.contains(&hex(h))));
    if !without.is_empty() {
        println!("{} pipelines have a shader that does not translate: not made", without.len());
    }
    if !todo.is_empty() && !stopped() {
        let phase = Instant::now();
        let done_out = append(&done_file)?;
        // (Read back by the runs: these are made beside the others, not before.)
        let slow_out = append(&dir.join("slow-pipelines.txt"))?;
        let bad_out = append(&bad_file)?;
        let times = Mutex::new(Times::default());
        let chunks: Vec<&[usize]> = todo.chunks(o.at_once.max(1)).collect();
        spread(
            "pipelines",
            jobs,
            &chunks,
            &times,
            |n, ms, _, _, how| {
                if ms >= SLOW_MS {
                    let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", all[n].key);
                }
                // (What the settings leave out is asked again next time:
                // the settings are not part of the fingerprint.)
                if how != 'x' {
                    let _ = writeln!(lock(&done_out), "{made_by} {} {how}", all[n].key);
                    lock(&made_now).push((n, how));
                }
            },
            |n, why| {
                println!("pipeline {n} {}: {why}", all[n].key);
                let _ = writeln!(lock(&bad_out), "{} {why}", all[n].key);
            },
            todo.len(),
            began,
        );
        times.into_inner().unwrap_or_else(|e| e.into_inner()).report("pipelines made", phase.elapsed().as_secs_f64(), jobs);
    }

    // 4. Those without static samplers into the library, as a run stores
    // them: the ones made now, and those of earlier times not stored yet.
    let made_now = made_now.into_inner().unwrap_or_else(|e| e.into_inner());
    let now: HashMap<usize, char> = made_now.into_iter().collect();
    let mut store: Vec<usize> = (0..all.len())
        .filter(|n| {
            let key = all[*n].key.as_str();
            now.get(n).or(done.get(key)).is_some_and(|how| *how == 'm') && !stored.contains(key)
        })
        .collect();
    store.sort_by_key(|&n| &all[n].shaders);
    if !o.no_library && !store.is_empty() && !stopped() {
        let phase = Instant::now();
        println!("{} pipelines without static samplers into the library, one process, {jobs} threads", store.len());
        let stored_out = append(&stored_file)?;
        let times = Mutex::new(Times::default());
        let ended = one_process_saving(&dir, "collect", &store, jobs, &times, |saved| {
            let mut out = lock(&stored_out);
            for n in saved {
                let _ = writeln!(out, "{fingerprint} {}", all[*n].key);
            }
        });
        lock(&times).started = 1;
        times.into_inner().unwrap_or_else(|e| e.into_inner()).report("library filled", phase.elapsed().as_secs_f64(), jobs);
        if let Some(why) = ended {
            println!("the process that fills the library ended badly ({why}): run again to go on");
        }
    }
    let waited = WAITED.load(Ordering::Relaxed);
    if waited > 0 {
        println!("{waited} times a process waited for memory before it started");
    }
    println!("all done in {:.0} s{}", began.elapsed().as_secs_f64(), if stopped() { " (stopped: run again to go on)" } else { "" });
    Ok(())
}

/// Hands `chunks` to `jobs` processes of `phase`, each a chunk at a time. A
/// process that ends badly costs the one it was at (`crashed` is told), and
/// another goes on after it.
#[allow(clippy::too_many_arguments)]
fn spread(
    phase: &str,
    jobs: usize,
    chunks: &[&[usize]],
    times: &Mutex<Times>,
    each: impl Fn(usize, f64, f64, bool, char) + Sync,
    crashed: impl Fn(usize, &str) + Sync,
    of: usize,
    began: Instant,
) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut rest = chunk;
                    while !rest.is_empty() && !stopped() {
                        let list: Vec<String> = rest.iter().map(usize::to_string).collect();
                        let mut made = 0;
                        room();
                        if stopped() {
                            break;
                        }
                        let ended = child(phase, &list.join(","), 1, times, |told| {
                            if let Told::Made(n, ms, translate_ms, there, how) = told {
                                made += 1;
                                each(n, ms, translate_ms, there, how);
                                let mut times = lock(times);
                                times.add(ms, translate_ms, how);
                                let count = times.ms.len();
                                if count.is_multiple_of(1000) {
                                    println!("{phase}: {count} of {of}, {:.0} s", began.elapsed().as_secs_f64());
                                }
                            }
                        });
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            // (Ended by us: nothing is wrong with the one it was at.)
                            _ if stopped() => break,
                            (Some(why), Some((&n, after))) => {
                                // The one it was at.
                                crashed(n, &why);
                                lock(times).crashed += 1;
                                rest = after;
                            }
                            _ => break,
                        }
                    }
                }
            });
        }
    });
}

/// One process of `phase` with `threads` threads for all of `these`; how it
/// ended if not well.
fn one_process(
    dir: &Path,
    phase: &str,
    these: &[usize],
    threads: usize,
    times: &Mutex<Times>,
    each: impl Fn(usize, f64, char),
) -> Option<String> {
    let list = dir.join(format!("warm-{phase}.txt"));
    let text: Vec<String> = these.iter().map(usize::to_string).collect();
    if let Err(e) = std::fs::write(&list, text.join("\n")) {
        return Some(e.to_string());
    }
    let ended = child(phase, &format!("@{}", list.display()), threads, times, |told| {
        if let Told::Made(n, ms, translate_ms, _, how) = told {
            each(n, ms, how);
            lock(times).add(ms, translate_ms, how);
        }
    });
    let _ = std::fs::remove_file(&list);
    ended
}

/// As [`one_process`]; `saved` is told the pipelines that are in the
/// library's file by now, after each writing of it.
fn one_process_saving(
    dir: &Path,
    phase: &str,
    these: &[usize],
    threads: usize,
    times: &Mutex<Times>,
    saved: impl Fn(&[usize]),
) -> Option<String> {
    let list = dir.join(format!("warm-{phase}.txt"));
    let text: Vec<String> = these.iter().map(usize::to_string).collect();
    if let Err(e) = std::fs::write(&list, text.join("\n")) {
        return Some(e.to_string());
    }
    let mut waiting = Vec::new();
    let began = Instant::now();
    let ended = child(phase, &format!("@{}", list.display()), threads, times, |told| match told {
        Told::Made(n, ms, translate_ms, there, how) => {
            if there {
                waiting.push(n);
            }
            let mut times = lock(times);
            times.add(ms, translate_ms, how);
            let count = times.ms.len();
            if count.is_multiple_of(1000) {
                println!("{phase}: {count} of {}, {:.0} s", these.len(), began.elapsed().as_secs_f64());
            }
        }
        Told::Saved => saved(&std::mem::take(&mut waiting)),
        _ => {}
    });
    let _ = std::fs::remove_file(&list);
    ended
}

/// Has a process do `these` (numbers with commas, or `@` and a file of
/// them); how it ended if not well.
fn child(phase: &str, these: &str, threads: usize, times: &Mutex<Times>, mut told: impl FnMut(Told)) -> Option<String> {
    let began = Instant::now();
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        Command::new(exe)
            .args(["warm", "--these", these, "--phase", phase, "--jobs", &threads.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(IDLE_PRIORITY_CLASS)
            .spawn()
    });
    let mut process = match spawned {
        Ok(process) => process,
        Err(e) => {
            // (Not the fault of the one it would have begun with.)
            println!("no process for {phase}: {e}");
            STOP.store(true, Ordering::Relaxed);
            return Some(e.to_string());
        }
    };
    let out = process.stdout.take()?;
    RUNNING.fetch_add(1, Ordering::Relaxed);
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut first = true;
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                let late = lock(&heard).elapsed() > LONGEST;
                if late || stopped() {
                    hung.store(late, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            if std::mem::take(&mut first) {
                let mut times = lock(times);
                times.started += 1;
                times.starting_s += began.elapsed().as_secs_f64();
            }
            let mut words = line.split(' ');
            match words.next() {
                Some("at") => told(Told::At),
                Some("saved") => told(Told::Saved),
                Some("made") => {
                    let mut next = || words.next();
                    if let (Some(n), Some(ms), Some(translate_ms), Some(there), Some(how)) =
                        (next(), next(), next(), next(), next())
                        && let (Ok(n), Ok(ms), Ok(translate_ms)) = (n.parse(), ms.parse(), translate_ms.parse())
                    {
                        told(Told::Made(n, ms, translate_ms, there == "1", how.chars().next().unwrap_or('r')));
                    }
                }
                Some("counts") => {
                    let mut counts = [0u64; 5];
                    for (c, word) in counts.iter_mut().zip(words) {
                        *c = word.parse().unwrap_or(0);
                    }
                    let mut times = lock(times);
                    // (The library's size is the same for all; the others add up.)
                    times.counts[0] = counts[0];
                    for (sum, c) in times.counts.iter_mut().zip(counts).skip(1) {
                        *sum += c;
                    }
                    told(Told::Counts);
                }
                _ => {}
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    RUNNING.fetch_sub(1, Ordering::Relaxed);
    if status.as_ref().is_ok_and(|s| s.success()) {
        return None;
    }
    Some(if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    })
}

/// What such a process does.
fn work(dir: &Path, shaders_dir: PathBuf, these: &str, phase: &str, threads: usize) -> Result<()> {
    let text = match these.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file).with_context(|| format!("reading {file}"))?,
        None => these.to_owned(),
    };
    let these: Vec<usize> =
        text.split([',', '\n']).filter(|n| !n.trim().is_empty()).map(|n| n.trim().parse().context("--these")).collect::<Result<_>>()?;
    // The static samplers' places are read, never given, here.
    known::use_caches(shaders_dir, dir.to_owned(), true);
    let out = Mutex::new(std::io::stdout());
    let say = |line: String| {
        let mut out = lock(&out);
        if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    };
    let tell = |n: usize, came: Option<known::Came>| match came {
        None => say(format!("at {n}")),
        Some(c) => say(format!("made {n} {:.2} {:.2} {} {}", c.ms, c.translate_ms, u8::from(c.there), c.how)),
    };
    match phase {
        "shaders" => known::translate(dir, &these, tell),
        "collect" | "verify" => known::collect(dir, &these, threads, SAVE_EVERY, tell, || say("saved".to_owned())),
        _ => known::make(dir, &these, tell),
    }
    let [library, loaded, made, hits, misses] = known::counts();
    say(format!("counts {library} {loaded} {made} {hits} {misses}"));
    // Without what a run's end does (nothing to save, the host's threads).
    std::process::exit(0)
}
