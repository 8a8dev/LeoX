//! One tracing setup for every binary.
//!
//! Filter with `LEOX_LOG` (falls back to `RUST_LOG`), e.g.
//! `LEOX_LOG=leox_loader=trace,info`. Debug and trace output exist
//! only in builds with the `diagnostics` feature; a plain release build
//! logs info and above whatever the filter asks for.
//!
//! `LEOX_LOG_FILE=<path>`: every line is added to that file too, without
//! colours (`leox play` names one for each start).

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

pub fn init(default_level: &str) {
    let filter = std::env::var("LEOX_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(default_level));
    // (Opened again right after it was made: a virus scanner may hold a new
    // file for a moment, so a refusal is tried again a few times.)
    let open = |path: &std::ffi::OsString| {
        let mut tries = 0;
        loop {
            match std::fs::OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => return Some(file),
                Err(_) if tries < 20 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(e) => {
                    eprintln!("LEOX_LOG_FILE: no log file ({e}); this run logs to this window only");
                    return None;
                }
            }
        }
    };
    let file = std::env::var_os("LEOX_LOG_FILE").filter(|path| !path.is_empty()).and_then(|path| open(&path));
    // `LEOX_LOG_ASYNC=1` (off by default): each finished line goes to a writer thread of
    // its own instead of being written (console + unbuffered file, one system call each)
    // on the thread that logged it. Same lines, same order. 2026-11-30: a 45-minute session
    // logged ~100 lines a second, bursts of thousands in pipeline compiles, on game threads.
    if std::env::var_os("LEOX_LOG_ASYNC").is_some_and(|v| v == "1") {
        let console = AsyncLog::start(Box::new(std::io::stderr()), "log writer (console)");
        let file_layer = file.map(|file| {
            let to_file = AsyncLog::start(Box::new(file), "log writer (file)");
            tracing_subscriber::fmt::layer().with_target(true).with_ansi(false).with_writer(to_file)
        });
        let _ = tracing_subscriber::registry()
            .with(CAP)
            .with(filter)
            .with(tracing_subscriber::fmt::layer().with_target(true).with_writer(console))
            .with(file_layer)
            .try_init();
        return;
    }
    let file = file.map(|file| {
        tracing_subscriber::fmt::layer()
            .with_target(true)
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(file))
    });
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(std::io::stderr),
        )
        .with(file)
        .try_init();
}

/// A log destination written by a thread of its own (`LEOX_LOG_ASYNC`): the logging
/// thread formats a line into an [`AsyncLine`] and sends it; the writer thread writes what
/// arrives through a buffer and flushes whenever nothing more is waiting.
#[derive(Clone)]
struct AsyncLog(std::sync::mpsc::Sender<Vec<u8>>);

impl AsyncLog {
    fn start(mut out: Box<dyn std::io::Write + Send>, name: &str) -> AsyncLog {
        use std::io::Write;
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let _ = std::thread::Builder::new().name(name.to_owned()).spawn(move || {
            let mut buffered = std::io::BufWriter::with_capacity(1 << 16, &mut out);
            while let Ok(line) = rx.recv() {
                let _ = buffered.write_all(&line);
                // Everything already queued, then one flush.
                while let Ok(more) = rx.try_recv() {
                    let _ = buffered.write_all(&more);
                }
                let _ = buffered.flush();
            }
            let _ = buffered.flush();
        });
        AsyncLog(tx)
    }
}

/// One line on its way to an [`AsyncLog`]: sent when the formatter drops it.
struct AsyncLine {
    bytes: Vec<u8>,
    to: std::sync::mpsc::Sender<Vec<u8>>,
}

impl std::io::Write for AsyncLine {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for AsyncLine {
    fn drop(&mut self) {
        if !self.bytes.is_empty() {
            let _ = self.to.send(std::mem::take(&mut self.bytes));
        }
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for AsyncLog {
    type Writer = AsyncLine;
    fn make_writer(&'a self) -> AsyncLine {
        AsyncLine { bytes: Vec::with_capacity(256), to: self.0.clone() }
    }
}
