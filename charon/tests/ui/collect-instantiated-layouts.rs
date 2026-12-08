//@ charon-args=--print-layouts --collect-instantiated-layouts
#![feature(trivial_bounds)]

struct Wrap<T>(Option<T>);
struct Grow<T>(T, *const Grow<(T, T)>);
struct Ref<'a>(&'a u8);
struct Holder<'a>(Wrap<&'a u16>);
fn instances(_: Wrap<bool>, _: (u8, &u32), _: Grow<u8>, _: Ref<'_>, _: Holder<'_>) {}
fn generic<T>(_: Option<T>) {}
fn opaque() -> impl Copy {
    0u8
}
fn uses_opaque() {
    let _ = Some(opaque());
}

// rustc evaluates the constant before we see it, so `Option<&u64>` isn't recorded
fn const_block() {
    let _ = const { size_of::<Option<&u8>>() };
}

// transitively reachable through generic instantiation, so `Option<&u8>` is recorded
fn doc_example() {
    fn foo<T>() -> usize {
        size_of::<Option<T>>()
    }
    foo::<&u8>();
}

// finite polymorphic recursion behind `&`: each depth reached directly also records its immediate
// `&`-pointee, while still terminating without expanding further.
enum Nested<'a, T> {
    Empty,
    Cons(T, &'a Nested<'a, (T, T)>),
}
fn finite_nested(_: Nested<'_, u8>, _: Nested<'_, (u8, u8)>) {}

// pointer expansion crosses at most one indirection: `&&DoubleRefTarget<u16>` stops at `&...`
// so `DoubleRefTarget<u16>` is not recorded.
struct DoubleRefTarget<T>(T);
struct OneHop<'a, T>(&'a &'a DoubleRefTarget<T>);
fn one_hop(_: OneHop<'_, u16>) {}

// by-value expansion descends through arrays and normalized associated-type fields.
struct ArrWrap<T>([Option<T>; 4]);
fn arr_wrap(_: ArrWrap<i16>) {}

struct AssocWrap<T: Tr>(Option<T::A>);
impl Tr for i8 {
    type A = i32;
}
fn assoc_wrap(_: AssocWrap<i8>) {}

// transitive collection follows custom `Drop` (including nested in aggregates/`Box`),
// `dyn` vtable methods (direct, DST struct tails, and `CoerceUnsized` smart pointers),
// closures, and generic consts.
struct Dropper<T>(T);
impl<T> Drop for Dropper<T> {
    fn drop(&mut self) {
        let _ = size_of::<Option<T>>();
    }
}
struct OuterDrop<T>(Dropper<T>);
fn uses_drop(
    _: OuterDrop<u16>,
    _: (Dropper<isize>,),
    _: [Dropper<usize>; 2],
    _: Box<Dropper<i8>>,
) {
    let _ = Dropper(0i64);
}

trait DynTr {
    fn m(&self) -> usize;
}
struct DynImpl<T>(T);
impl<T> DynTr for DynImpl<T> {
    fn m(&self) -> usize {
        size_of::<Option<T>>()
    }
}
struct DstWrap<T: ?Sized>(u8, T);
fn uses_dyn(x: &DynImpl<u128>) -> &dyn DynTr {
    x
}
fn uses_dyn_dst_tail(x: &DstWrap<DynImpl<char>>) -> &DstWrap<dyn DynTr> {
    x
}
fn uses_dyn_rc(x: std::rc::Rc<DynImpl<u64>>) -> std::rc::Rc<dyn DynTr> {
    x
}
fn uses_dyn_send(x: Box<Dropper<(u8, u16)>>) -> Box<dyn Send> {
    x
}

fn call_closure<T>(_: T) -> usize {
    let f = || size_of::<Option<T>>();
    f()
}
fn uses_closure() {
    let _ = call_closure(0i128);
}

fn with_const<T>() -> usize {
    const { size_of::<Option<T>>() }
}
fn uses_const() {
    let _ = with_const::<u32>();
}

// instantiated layouts are useful here!
fn check_equal<T>(size: usize) {
    assert!(size == const { size_of::<T>() })
}
fn do_check() {
    check_equal::<Option<&u64>>(const { size_of::<Option<&u64>>() })
}

// `S<u8>` is evaluated in the empty environment, so it records its real global layout (`u8`),
// ignoring `trivial_clause`'s `where u8: Tr<A = u64>`. Meanwhile `S2<u8>` relies on an unimplemented
// trait clause, so it is not recorded.
trait Tr {
    type A;
}
impl Tr for u8 {
    type A = u8;
}
struct S<T: Tr>(T::A);
fn trivial_clause(_: S<u8>)
where
    u8: Tr<A = u64>,
{
}

trait Tr2 {
    type A;
}
struct S2<T: Tr2>(T::A);
fn trivial_clause_unimpl(_: S2<u8>)
where
    u8: Tr2<A = u64>,
{
}

// `TrivialOuter<u8>` is closed in `trivial_unknown`, but fails trait resolution in the empty
// environment; neither it nor `NeedsBound<u8>` should be recorded with `UNKNOWN(...)` trait refs.
trait Unimpl {}
impl Unimpl for u64 {}
struct NeedsBound<U: Unimpl>(u8, core::marker::PhantomData<U>);
struct TrivialOuter<T: Tr>(NeedsBound<T::A>)
where
    T::A: Unimpl;
fn trivial_unknown(_: TrivialOuter<u8>)
where
    u8: Tr<A = u64>,
{
}
