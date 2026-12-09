//@ rustc-args=--target x86_64-unknown-linux-gnu
//@ charon-args=--mir=elaborated
use core::future::Future;

#[target_feature(enable = "avx2")]
pub unsafe fn make_closure() -> impl Fn() -> u32 {
    || 42
}

#[target_feature(enable = "avx2")]
pub unsafe fn make_fn_ptr() -> fn() -> u32 {
    || 42
}

#[target_feature(enable = "avx2")]
pub unsafe fn make_nested_closure() -> impl Fn() -> u32 {
    let f = || || 42;
    f()
}

#[target_feature(enable = "avx2")]
pub unsafe fn make_async() -> impl Future<Output = u32> {
    async { 42 }
}
