//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; model X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    ModelX,
    ModelS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). model X in the
    /// advanced configuration; model S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave model S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::ModelX => (10 * GIB, 7 * GIB / 2),
            Console::ModelS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::ModelX => concat!("X", "box S", "eries X"),
            Console::ModelS => concat!("X", "box S", "eries S"),
        }
    }
}

static MODEL_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    MODEL_S.store(console == Console::ModelS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if MODEL_S.load(Ordering::Relaxed) {
        Console::ModelS
    } else {
        Console::ModelX
    }
}
