//@ charon-args=--print-layouts --collect-instantiated-layouts --opaque test_crate::OPAQUE_CONST
// Opaque globals must not have their MIR walked by `--collect-instantiated-layouts`.
pub const OPAQUE_CONST: usize = size_of::<Option<u16>>();
pub const VISIBLE_CONST: usize = size_of::<Option<u8>>();
