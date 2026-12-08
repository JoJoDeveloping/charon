//@ charon-args=--print-layouts --collect-instantiated-layouts
struct DirectHolder<T>(Option<T>);
struct ArrayHolder<T>([Option<T>; 4]);
struct NestedArrayHolder<T>([[Option<T>; 2]; 3]);
struct SliceHolder<T>([Option<T>]);

fn use_holders(
    _: ArrayHolder<u8>,
    _: NestedArrayHolder<bool>,
    _: &SliceHolder<u16>,
    _: DirectHolder<&'_ u32>,
) {
}
