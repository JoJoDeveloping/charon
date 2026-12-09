//@ revisions=default,desugar
//@[desugar] charon-args=--precise-drops --desugar-drops
//@[default] charon-args=--precise-drops
pub trait Tr {}
impl Tr for u32 {}

pub fn make_dyn(x: &mut u32) -> &mut dyn Tr {
    x
}

pub unsafe fn drop_noop_ptr(p: *mut u32) {
    unsafe {
        core::ptr::drop_in_place(p);
    }
}
