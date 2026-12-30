//! Clock used by timing-sensitive renderer paths.
//!
//! `std::time::Instant` panics on `wasm32-unknown-unknown`, so the web build
//! reads a browser clock instead.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::time::Instant;

#[cfg(target_arch = "wasm32")]
pub(crate) use wasm::Instant;

#[cfg(target_arch = "wasm32")]
mod wasm {
    use std::ops::{Add, Sub};
    use std::time::Duration;

    /// Millisecond timestamp from the browser clock.
    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
    pub(crate) struct Instant(f64);

    impl Instant {
        pub(crate) fn now() -> Self {
            Self(js_sys::Date::now())
        }

        pub(crate) fn elapsed(&self) -> Duration {
            Self::now().duration_since(*self)
        }

        pub(crate) fn duration_since(&self, earlier: Instant) -> Duration {
            Duration::from_secs_f64(((self.0 - earlier.0) / 1000.0).max(0.0))
        }
    }

    impl Add<Duration> for Instant {
        type Output = Self;

        fn add(self, duration: Duration) -> Self {
            Self(self.0 + duration.as_secs_f64() * 1000.0)
        }
    }

    impl Sub<Duration> for Instant {
        type Output = Self;

        fn sub(self, duration: Duration) -> Self {
            Self(self.0 - duration.as_secs_f64() * 1000.0)
        }
    }
}
