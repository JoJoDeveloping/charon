use crate::transform::TransformCtx;
use crate::transform::ctx::UllbcPass;
use crate::ullbc_ast::*;

fn is_noop_destruct(glue: &FnPtr) -> bool {
    match glue.kind.as_ref() {
        FnPtrKind::Trait(tref, _) => matches!(
            &tref.kind,
            TraitRefKind::BuiltinOrAuto {
                builtin_data: BuiltinImplData::NoopDestruct,
                ..
            }
        ),
        _ => false,
    }
}

fn is_trivial_drop(stmt: &Terminator) -> bool {
    matches!(
        &stmt.kind,
        TerminatorKind::Drop { fn_ptr, .. }
            if is_noop_destruct(fn_ptr)
    )
}

pub struct Transform;
impl UllbcPass for Transform {
    fn transform_body(&self, _ctx: &mut TransformCtx, body: &mut ullbc_ast::ExprBody) {
        for block in &mut body.body {
            if is_trivial_drop(&block.terminator)
                && let TerminatorKind::Drop { place, target, .. } = &block.terminator.kind
            {
                let target = *target;
                // Preserve place evaluation (e.g. deref/field-offset/indexing UB) on projected
                // places, matching `translate_bodies.rs`'s `PlaceMention` handling.
                if !place.is_local() {
                    let span = block.terminator.span;
                    block.statements.push(Statement::new(
                        span,
                        StatementKind::PlaceMention(place.clone()),
                    ));
                }
                block.terminator.kind = TerminatorKind::Goto { target };
            }
        }
    }
}
