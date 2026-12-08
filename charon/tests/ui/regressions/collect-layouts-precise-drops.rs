//@ charon-args=--precise-drops --collect-instantiated-layouts --print-layouts
// Verify `--collect-instantiated-layouts` works under `--precise-drops` even in a crate with no
// monomorphic functions or ADTs.
pub struct Wrap<T>([Option<T>; 2]);
pub fn poly<T>(_: Wrap<bool>, _: T) {}
