//! Transitive monomorphic layout collection for `--collect-instantiated-layouts`.
//!
//! During polymorphic translation, `translate_ty` seeds `TranslateCtx::monomorphic_layout_tys`
//! with every closed monomorphic generic ADT/tuple/closure it encounters syntactically. That
//! catches concrete types written in polymorphic items, signatures, and monomorphic ADT fields,
//! but misses instantiations formed by substituting generic bodies (e.g.
//! `fn foo<T>() -> usize { size_of::<Option<T>>() }; foo::<&u8>()`).
//!
//! After the main translation queue finishes (while `tcx` is still live), this pass traverses the
//! monomorphically reachable call graph of translated bodies using `rustc`'s `ty::Instance`
//! resolution under an empty `ParamEnv` (`TypingMode::PostAnalysis`), expands every reached type's
//! by-value fields and immediate pointees, and records the layout of every concrete instantiation
//! whose `TypeDecl` is present in `ctx.translated`.
//!
//! We recurse into immediate pointees because the layout of pointees is important for the aliasing
//! model, but we stop following pointers after 1 indirection. This is only relevant for non-uniform
//! types like `struct Rec<T>(&'static Rec<(T, T)>)`.

use charon_lib::ast::*;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId as RDefId;
use rustc_middle::mir;
use rustc_middle::mir::visit::Visitor as _;
use rustc_middle::traits::ImplSource;
use rustc_middle::ty::{self, CallerBoundsIterator as _, TyCtxt, TypeVisitableExt as _};
use rustc_trait_elaboration::{erase_and_norm, erase_free_regions};

use crate::frontend as front;
use crate::frontend::SInto as _;

use super::get_mir::get_mir_for_def_id;
use super::translate_crate::TransItemSource;
use super::translate_ctx::{ItemOrModuleId, ItemTransCtx, TranslateCtx};
use super::translate_generics::BindingLevel;

/// Non-deduplicating type-tree size check (`ty.walk()` deduplicates shared subtrees, so an
/// exponential tuple DAG like `GrowBox<((u8, u8), ...)>` looks small to `ty.walk()` but blows up
/// `erase_and_norm` and rustc's `needs_drop_components`).
fn ty_tree_exceeds(ty: ty::Ty<'_>, budget: &mut usize) -> bool {
    if *budget == 0 {
        return true;
    }
    *budget -= 1;
    match ty.kind() {
        ty::Tuple(elems) => elems.iter().any(|t| ty_tree_exceeds(t, budget)),
        ty::Adt(_, args)
        | ty::Closure(_, args)
        | ty::Coroutine(_, args)
        | ty::CoroutineWitness(_, args) => args.types().any(|t| ty_tree_exceeds(t, budget)),
        ty::FnDef(_, args) => args
            .skip_binder()
            .types()
            .any(|t| ty_tree_exceeds(t, budget)),
        ty::Alias(_, alias) => alias.args.types().any(|t| ty_tree_exceeds(t, budget)),
        ty::Array(elem, _)
        | ty::Slice(elem)
        | ty::Pat(elem, _)
        | ty::Ref(_, elem, _)
        | ty::RawPtr(elem, _) => ty_tree_exceeds(*elem, budget),
        _ => false,
    }
}

enum WorkItem<'tcx> {
    Enter(ty::Instance<'tcx>),
    Exit(RDefId),
}

fn is_resolvable_instance_def_kind(kind: DefKind) -> bool {
    matches!(
        kind,
        DefKind::Fn
            | DefKind::AssocFn
            | DefKind::Const
            | DefKind::AssocConst
            | DefKind::AnonConst
            | DefKind::Static { .. }
            | DefKind::Closure
            | DefKind::SyntheticCoroutineBody
    )
}

struct CollectorState<'tcx> {
    tcx: TyCtxt<'tcx>,
    typing_env: ty::TypingEnv<'tcx>,
    /// Translated real ADTs/closures mapped to whether their `TypeDecl` is transparent (i.e. has
    /// fields/variants in `ctx.translated`, as opposed to `Opaque`).
    translated_adt_defs: HashMap<RDefId, bool>,
    translated_body_defs: HashSet<RDefId>,
    synced_type_count: usize,
    synced_fun_count: usize,
    synced_global_count: usize,
    // Reached before their defining item existed in `ctx.translated`; drained straight into
    // `collected_tys` / `worklist` if a layout-driven translation adds that definition later.
    pending_adt_tys: HashMap<RDefId, Vec<ty::Ty<'tcx>>>,
    pending_body_instances: HashMap<RDefId, Vec<ty::Instance<'tcx>>>,
    deferred_instances: HashSet<ty::Instance<'tcx>>,
    // Explicit DFS stack with per-`DefId` active recursion counts bounded by `tcx.recursion_limit()`
    // (mirroring `rustc_monomorphize::collector`) so invalid polymorphic recursion terminates before
    // rustc's late monomorphization check runs, without imposing an arbitrary global instance cap.
    worklist: Vec<WorkItem<'tcx>>,
    recursion_depths: HashMap<RDefId, usize>,
    hit_limit: bool,
    visited_instances: HashSet<ty::Instance<'tcx>>,
    visited_drop_tys: HashSet<ty::Ty<'tcx>>,
    /// The set of monomorphized types we have visited and for which
    /// the result has been added to `collected_tys`. This is a
    /// superset of `expanded_with_ptrs`.
    expanded_by_value: HashSet<ty::Ty<'tcx>>,
    /// The set of types in `expanded_with_ptrs` that were visited in
    /// "follow-pointers" mode, i.e. where we also recursed into pointees
    /// while visiting.
    expanded_with_ptrs: HashSet<ty::Ty<'tcx>>,
    collected_tys: Vec<ty::Ty<'tcx>>,
}

impl<'tcx> CollectorState<'tcx> {
    fn ty_exceeds_limit(&mut self, ty: ty::Ty<'tcx>) -> bool {
        if ty_tree_exceeds(ty, &mut { self.tcx.type_length_limit().0 }) {
            self.hit_limit = true;
            true
        } else {
            false
        }
    }

    fn args_exceed_limit(&mut self, args: ty::GenericArgs<'tcx>) -> bool {
        let mut budget = self.tcx.type_length_limit().0;
        if args.types().any(|t| ty_tree_exceeds(t, &mut budget)) {
            self.hit_limit = true;
            true
        } else {
            false
        }
    }

    fn normalize_mono_ty(&self, ty: ty::Ty<'tcx>) -> ty::Ty<'tcx> {
        debug_assert!(!ty.has_non_region_param());
        erase_and_norm(
            self.tcx,
            self.typing_env,
            ty::set_aliases_to_non_rigid(self.tcx, ty),
        )
    }

    fn enqueue_def(&mut self, def_id: RDefId, args: ty::GenericArgs<'tcx>) {
        if !is_resolvable_instance_def_kind(self.tcx.def_kind(def_id))
            || self.args_exceed_limit(args)
        {
            return;
        }
        let args = erase_free_regions(self.tcx, args);
        debug_assert!(!args.has_non_region_param());
        if let Ok(Some(inst)) = ty::Instance::try_resolve(self.tcx, self.typing_env, def_id, args) {
            self.enqueue_instance(inst);
        }
    }

    /// Iteratively enqueue custom `Drop::drop` impls for `root_ty` and any owned components that
    /// drop glue will drop (structs, enums, tuples, arrays, slices, closure upvars, and `Box`),
    /// bounded in depth and type-tree size to terminate on invalid polymorphic `Box` recursion.
    fn enqueue_drops_of_ty(&mut self, root_ty: ty::Ty<'tcx>) {
        let mut stack = vec![(root_ty, 0usize)];
        while let Some((ty, depth)) = stack.pop() {
            if !self.tcx.recursion_limit().value_within_limit(depth) {
                self.hit_limit = true;
                break;
            }
            if self.ty_exceeds_limit(ty) {
                break;
            }
            let ty = self.normalize_mono_ty(ty);
            if !ty.needs_drop(self.tcx, self.typing_env) || !self.visited_drop_tys.insert(ty) {
                continue;
            }
            let next_depth = depth + 1;
            match ty.kind() {
                ty::Adt(adt, args) => {
                    if adt.is_manually_drop() {
                        continue;
                    }
                    if adt.destructor(self.tcx).is_some()
                        && let Some(drop_trait) = self.tcx.lang_items().drop_trait()
                        && let Some(drop_method) = self
                            .tcx
                            .associated_items(drop_trait)
                            .in_definition_order()
                            .next()
                    {
                        // Resolve `<ty as Drop>::drop` so `Instance::try_resolve` computes the
                        // `impl Drop` args (which can differ from the ADT's args, e.g. extra lifetimes).
                        self.enqueue_def(drop_method.def_id, self.tcx.mk_args(&[ty.into()]));
                    }
                    if adt.is_box() {
                        // `Box<T, A>` owns `T` behind a raw pointer (`needs_drop` is false on `*const T`),
                        // so traverse explicitly into the pointee and allocator.
                        stack.push((args.type_at(0), next_depth));
                        for arg_ty in args.types().skip(1) {
                            stack.push((arg_ty, next_depth));
                        }
                    } else if !adt.is_union() {
                        for f in adt.all_fields() {
                            stack.push((f.ty(self.tcx, *args).skip_normalization(), next_depth));
                        }
                    }
                }
                ty::Tuple(elems) => {
                    for elem in *elems {
                        stack.push((elem, next_depth));
                    }
                }
                ty::Array(elem, _) | ty::Slice(elem) | ty::Pat(elem, _) => {
                    stack.push((*elem, next_depth));
                }
                ty::Closure(_, args) => {
                    for upvar_ty in args.as_closure().upvar_tys() {
                        stack.push((upvar_ty, next_depth));
                    }
                }
                _ => {}
            }
        }
    }

    fn enqueue_instance(&mut self, inst: ty::Instance<'tcx>) {
        let ty::InstanceKind::Item(def_id) = inst.def else {
            return;
        };
        if self.tcx.is_foreign_item(def_id) || self.args_exceed_limit(inst.args) {
            return;
        }
        if self.translated_body_defs.contains(&def_id)
            // Inline `const { ... }` blocks are inlined into their enclosing Charon
            // bodies rather than appearing in `global_decls`.
            || matches!(self.tcx.def_kind(def_id), DefKind::AnonConst)
        {
            if self.visited_instances.insert(inst) {
                self.worklist.push(WorkItem::Enter(inst));
            }
        } else if self.deferred_instances.insert(inst) {
            self.pending_body_instances
                .entry(def_id)
                .or_default()
                .push(inst);
        }
    }

    fn flush_pending_adts(&mut self, tys: Vec<ty::Ty<'tcx>>, is_transparent: bool) {
        for ty in tys {
            let has_non_lt_args = match ty.kind() {
                ty::Adt(_, args) => args
                    .iter()
                    .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_))),
                ty::Closure(_, args) => args
                    .as_closure()
                    .parent_args()
                    .iter()
                    .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_))),
                _ => false,
            };
            if has_non_lt_args {
                self.collected_tys.push(ty);
            }
            if is_transparent && let ty::Adt(adt, args) = ty.kind() {
                let follow_ptrs = self.expanded_with_ptrs.contains(&ty);
                for f in adt.all_fields() {
                    self.expand_ty(f.ty(self.tcx, *args).skip_normalization(), follow_ptrs);
                }
            }
        }
    }

    fn register_body_def(&mut self, def_id: RDefId, new_roots: &mut Vec<RDefId>) {
        if !self.translated_body_defs.insert(def_id) {
            return;
        }
        if let Some(pending) = self.pending_body_instances.remove(&def_id) {
            for inst in pending.into_iter().rev() {
                self.deferred_instances.remove(&inst);
                self.enqueue_instance(inst);
            }
        }
        // Seed translated non-closure bodies with no non-lifetime generic parameters and no
        // non-region `where` clauses (clauses like `where u8: Tr<A = u64>` can alter layouts).
        if !matches!(self.tcx.def_kind(def_id), DefKind::Closure)
            && !self
                .tcx
                .generics_of(def_id)
                .requires_monomorphization(self.tcx)
            && !self
                .tcx
                .param_env(def_id)
                .caller_bounds()
                .all_clauses_interned(self.tcx)
                .iter()
                .any(|clause| {
                    !matches!(
                        clause.kind().skip_binder(),
                        ty::ClauseKind::RegionOutlives(_) | ty::ClauseKind::TypeOutlives(_)
                    )
                })
        {
            new_roots.push(def_id);
        }
    }

    fn unsized_dyn_tail(
        &self,
        mut src_ty: ty::Ty<'tcx>,
        mut tgt_ty: ty::Ty<'tcx>,
    ) -> Option<(ty::Ty<'tcx>, ty::Ty<'tcx>)> {
        loop {
            if let (Some(src), Some(tgt)) = (src_ty.builtin_deref(true), tgt_ty.builtin_deref(true))
            {
                return Some(self.tcx.struct_lockstep_tails_raw(src, tgt, |ty| {
                    self.normalize_mono_ty(ty.skip_normalization())
                }));
            }
            match (src_ty.kind(), tgt_ty.kind()) {
                (ty::Adt(def, src_args), ty::Adt(_, tgt_args)) => {
                    let coerce_trait = self.tcx.lang_items().coerce_unsized_trait()?;
                    let tref = ty::TraitRef::new(self.tcx, coerce_trait, [src_ty, tgt_ty]);
                    let Ok(ImplSource::UserDefined(impl_data)) = self
                        .tcx
                        .codegen_select_candidate(self.typing_env.as_query_input(tref))
                    else {
                        return None;
                    };
                    let info = self.tcx.coerce_unsized_info(impl_data.impl_def_id).ok()?;
                    let ty::adjustment::CustomCoerceUnsized::Struct(i) = info.custom_kind?;
                    let field = &def.non_enum_variant().fields[i];
                    src_ty =
                        self.normalize_mono_ty(field.ty(self.tcx, *src_args).skip_normalization());
                    tgt_ty =
                        self.normalize_mono_ty(field.ty(self.tcx, *tgt_args).skip_normalization());
                }
                (ty::Pat(a, _), ty::Pat(b, _)) => {
                    src_ty = *a;
                    tgt_ty = *b;
                }
                _ => return None,
            }
        }
    }

    /// Recursively collect `ty` and all of its embedded by-value fields. When `follow_ptrs` is
    /// true, also cross one indirection (`&`, `*const`/`*mut`) with `follow_ptrs = false`.
    fn expand_ty(&mut self, ty: ty::Ty<'tcx>, follow_ptrs: bool) {
        if self.ty_exceeds_limit(ty) {
            return;
        }
        let ty = self.normalize_mono_ty(ty);
        let first_time = if follow_ptrs {
            if !self.expanded_with_ptrs.insert(ty) {
                // We were already fully visited.
                return;
            }
            self.expanded_by_value.insert(ty)
        } else {
            if !self.expanded_by_value.insert(ty) {
                return;
            }
            true
        };

        match ty.kind() {
            ty::FnDef(def_id, args) => {
                let args = erase_free_regions(self.tcx, args.skip_binder());
                self.enqueue_def(*def_id, args);
                for arg_ty in args.types() {
                    self.expand_ty(arg_ty, follow_ptrs);
                }
            }
            ty::Closure(def_id, args) => {
                self.enqueue_def(*def_id, *args);
                if first_time
                    && args
                        .as_closure()
                        .parent_args()
                        .iter()
                        .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_)))
                {
                    if self.translated_adt_defs.contains_key(def_id) {
                        self.collected_tys.push(ty);
                    } else {
                        self.pending_adt_tys.entry(*def_id).or_default().push(ty);
                    }
                }
                for upvar_ty in args.as_closure().upvar_tys() {
                    self.expand_ty(upvar_ty, follow_ptrs);
                }
            }
            ty::Array(elem, _) | ty::Slice(elem) | ty::Pat(elem, _) => {
                self.expand_ty(*elem, follow_ptrs);
            }
            ty::Tuple(elems) => {
                if first_time && !elems.is_empty() {
                    self.collected_tys.push(ty);
                }
                for elem in *elems {
                    self.expand_ty(elem, follow_ptrs);
                }
            }
            ty::Ref(_, pointee, _) | ty::RawPtr(pointee, _) if follow_ptrs => {
                self.expand_ty(*pointee, false);
            }
            ty::Adt(adt, args) => {
                let is_transparent = match self.translated_adt_defs.get(&adt.did()) {
                    Some(&is_transparent) => {
                        if first_time
                            && args
                                .iter()
                                .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_)))
                        {
                            self.collected_tys.push(ty);
                        }
                        is_transparent
                    }
                    None => {
                        if first_time {
                            self.pending_adt_tys.entry(adt.did()).or_default().push(ty);
                        }
                        false
                    }
                };
                if is_transparent {
                    for f in adt.all_fields() {
                        self.expand_ty(f.ty(self.tcx, *args).skip_normalization(), follow_ptrs);
                    }
                } else if follow_ptrs {
                    // Opaque (or untranslated) ADTs may hold `T` behind a pointer (e.g. `Box<T>`,
                    // `Vec<T>`, `Rc<T>`), so expand type arguments with `follow_ptrs = false`
                    // rather than peeking at hidden fields.
                    for arg_ty in args.types() {
                        self.expand_ty(arg_ty, false);
                    }
                }
            }
            _ => {}
        }
    }

    fn visit_body(&mut self, body: &mir::Body<'tcx>, args: ty::GenericArgs<'tcx>) {
        let mut visitor = MirLayoutVisitor {
            state: self,
            body,
            args,
        };
        visitor.visit_body(body);
    }
}

struct MirLayoutVisitor<'a, 'b, 'tcx> {
    state: &'a mut CollectorState<'tcx>,
    body: &'b mir::Body<'tcx>,
    args: ty::GenericArgs<'tcx>,
}

impl<'tcx> MirLayoutVisitor<'_, '_, 'tcx> {
    fn subst_ty(&mut self, ty: ty::Ty<'tcx>) -> Option<ty::Ty<'tcx>> {
        let ty = ty::EarlyBinder::bind(self.state.tcx, ty)
            .instantiate(self.state.tcx, self.args)
            .skip_normalization();
        if self.state.ty_exceeds_limit(ty) {
            return None;
        }
        Some(self.state.normalize_mono_ty(ty))
    }
}

impl<'tcx> mir::visit::Visitor<'tcx> for MirLayoutVisitor<'_, '_, 'tcx> {
    fn visit_ty(&mut self, ty: ty::Ty<'tcx>, _ctx: mir::visit::TyContext) {
        if let Some(mono_ty) = self.subst_ty(ty) {
            self.state.expand_ty(mono_ty, true);
        }
    }

    fn visit_const_operand(&mut self, constant: &mir::ConstOperand<'tcx>, location: mir::Location) {
        self.super_const_operand(constant, location);
        if let mir::Const::Unevaluated(uv, _) = constant.const_ {
            let uv_args = ty::EarlyBinder::bind(self.state.tcx, uv.args)
                .instantiate(self.state.tcx, self.args)
                .skip_normalization();
            if self.state.args_exceed_limit(uv_args) {
                return;
            }
            let uv_args = erase_and_norm(
                self.state.tcx,
                self.state.typing_env,
                ty::set_aliases_to_non_rigid(self.state.tcx, uv_args),
            );
            for arg in uv_args.types() {
                self.state.expand_ty(arg, true);
            }
            if let Some(promoted) = uv.promoted {
                let pbody = rustc_const_uneval::promoted_body(
                    self.state.tcx,
                    uv.def,
                    promoted,
                    Clone::clone,
                );
                self.state.visit_body(&pbody, uv_args);
            } else {
                self.state.enqueue_def(uv.def, uv_args);
            }
        }
    }

    fn visit_terminator(&mut self, terminator: &mir::Terminator<'tcx>, location: mir::Location) {
        self.super_terminator(terminator, location);
        if let mir::TerminatorKind::Drop { place, .. } = &terminator.kind
            && let Some(mono_ty) =
                self.subst_ty(place.ty(&self.body.local_decls, self.state.tcx).ty)
        {
            self.state.expand_ty(mono_ty, true);
            self.state.enqueue_drops_of_ty(mono_ty);
        }
    }

    fn visit_rvalue(&mut self, rvalue: &mir::Rvalue<'tcx>, location: mir::Location) {
        self.super_rvalue(rvalue, location);
        if let mir::Rvalue::Cast(
            mir::CastKind::PointerCoercion(ty::adjustment::PointerCoercion::Unsize, _),
            operand,
            target_ty,
        ) = rvalue
            && let Some(mono_src) =
                self.subst_ty(operand.ty(&self.body.local_decls, self.state.tcx))
            && let Some(mono_tgt) = self.subst_ty(*target_ty)
            && let Some((src_tail, tgt_tail)) = self.state.unsized_dyn_tail(mono_src, mono_tgt)
            && !matches!(src_tail.kind(), ty::Dynamic(..))
            && let ty::Dynamic(preds, _) = tgt_tail.kind()
        {
            if let Some(principal) = preds.principal() {
                let poly_tref = principal.with_self_ty(self.state.tcx, src_tail);
                let tref = self
                    .state
                    .tcx
                    .instantiate_bound_regions_with_erased(poly_tref);
                for entry in self.state.tcx.vtable_entries(tref) {
                    if let ty::VtblEntry::Method(inst) = entry {
                        self.state.enqueue_instance(*inst);
                    }
                }
            }
            self.state.enqueue_drops_of_ty(src_tail);
        }
    }
}

impl<'tcx> TranslateCtx<'tcx> {
    /// Register newly populated declarations (including any translated synchronously via
    /// `get_or_translate`), flushing only the deferred items now unblocked by them.
    fn sync_translated_items(&self, state: &mut CollectorState<'tcx>, new_roots: &mut Vec<RDefId>) {
        let tcx = self.tcx;
        let type_count = self.translated.type_decls.elem_count();
        if type_count != state.synced_type_count {
            state.synced_type_count = type_count;
            for (tid, tdecl) in self.translated.type_decls.iter_enumerated() {
                if let Some(src) = self.reverse_id_map.get(&ItemId::Type(tid))
                    && let Some(rdef_id) = src.def_id().as_real_def_id()
                {
                    let is_transparent = matches!(
                        tdecl.kind,
                        TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_) | TypeDeclKind::Union(_)
                    );
                    if state
                        .translated_adt_defs
                        .insert(rdef_id, is_transparent)
                        .is_none()
                        && let Some(pending) = state.pending_adt_tys.remove(&rdef_id)
                    {
                        state.flush_pending_adts(pending, is_transparent);
                    }
                }
            }
        }

        let fun_count = self.translated.fun_decls.elem_count();
        if fun_count != state.synced_fun_count {
            state.synced_fun_count = fun_count;
            for (fid, fdecl) in self.translated.fun_decls.iter_enumerated() {
                if matches!(fdecl.body, Body::Unstructured(_) | Body::Structured(_))
                    && let Some(src) = self.reverse_id_map.get(&ItemId::Fun(fid))
                {
                    if let Some(rdef_id) = src.def_id().as_real_def_id()
                        && is_resolvable_instance_def_kind(tcx.def_kind(rdef_id))
                    {
                        state.register_body_def(rdef_id, new_roots);
                    } else if let Some(rdef_id) = src.def_id().derived_base().as_real_def_id()
                        && matches!(tcx.def_kind(rdef_id), DefKind::Closure)
                    {
                        state.register_body_def(rdef_id, new_roots);
                    }
                }
            }
        }

        let global_count = self.translated.global_decls.elem_count();
        if global_count != state.synced_global_count {
            state.synced_global_count = global_count;
            for (gid, gdecl) in self.translated.global_decls.iter_enumerated() {
                if gdecl.item_meta.opacity.is_transparent()
                    && let Some(src) = self.reverse_id_map.get(&ItemId::Global(gid))
                    && let Some(rdef_id) = src.def_id().as_real_def_id()
                    && is_resolvable_instance_def_kind(tcx.def_kind(rdef_id))
                {
                    state.register_body_def(rdef_id, new_roots);
                }
            }
        }
    }

    fn drain_worklist(&self, state: &mut CollectorState<'tcx>) {
        let tcx = self.tcx;
        let prev_collected = state.collected_tys.len();
        state.hit_limit = false;
        while let Some(item) = state.worklist.pop() {
            match item {
                WorkItem::Enter(inst) => {
                    let def_id = inst.def_id();
                    let depth = state.recursion_depths.get(&def_id).copied().unwrap_or(0);
                    if !tcx.recursion_limit().value_within_limit(depth) {
                        state.hit_limit = true;
                        break;
                    }
                    *state.recursion_depths.entry(def_id).or_default() += 1;
                    state.worklist.push(WorkItem::Exit(def_id));
                    let start = state.worklist.len();
                    let front_def_id: front::DefId = def_id.sinto(&self.frontend_state);
                    if let Some(body) = get_mir_for_def_id(tcx, &front_def_id) {
                        state.visit_body(&body, inst.args);
                    }
                    if state.hit_limit {
                        break;
                    }
                    state.worklist[start..].reverse();
                }
                WorkItem::Exit(def_id) => {
                    *state.recursion_depths.get_mut(&def_id).unwrap() -= 1;
                }
            }
        }
        if state.hit_limit {
            // This root hit `recursion_limit` or `type_length_limit` (invalid polymorphic
            // recursion that rustc will reject in `after_analysis`); discard its partial
            // `collected_tys` so we don't spend time translating deeply nested overflow types.
            state.worklist.clear();
            state.recursion_depths.clear();
            state.collected_tys.truncate(prev_collected);
            state.hit_limit = false;
        }
    }

    pub(crate) fn collect_transitive_monomorphic_layouts(&mut self) {
        let _guard = charon_lib::timing::scope("collect-transitive-mono-layouts");
        let tcx = self.tcx;
        let typing_env = ty::TypingEnv::new(ty::ParamEnv::empty(), ty::TypingMode::PostAnalysis);
        let owner_rdef_id = rustc_span::def_id::CRATE_DEF_ID.to_def_id();
        let owner_def_id: front::DefId = owner_rdef_id.sinto(&self.frontend_state);
        let owner_item_src = TransItemSource::polymorphic(&owner_def_id);
        let owner_item_id = ItemOrModuleId::Module(owner_rdef_id);
        let span = Span::dummy();

        let mut state = CollectorState {
            tcx,
            typing_env,
            translated_adt_defs: HashMap::default(),
            translated_body_defs: HashSet::default(),
            synced_type_count: 0,
            synced_fun_count: 0,
            synced_global_count: 0,
            pending_adt_tys: HashMap::default(),
            pending_body_instances: HashMap::default(),
            deferred_instances: HashSet::default(),
            worklist: Vec::new(),
            recursion_depths: HashMap::default(),
            hit_limit: false,
            visited_instances: HashSet::default(),
            visited_drop_tys: HashSet::default(),
            expanded_with_ptrs: HashSet::default(),
            expanded_by_value: HashSet::default(),
            collected_tys: Vec::new(),
        };
        let mut seen_seeds = HashSet::default();
        let mut new_roots = Vec::new();
        self.sync_translated_items(&mut state, &mut new_roots);

        loop {
            // Expand syntactic seeds before enqueueing roots to preserve translation order on the
            // initial wave and cover concrete types in polymorphic items and signatures.
            for seeded_ty in std::mem::take(&mut self.monomorphic_layout_tys) {
                if seen_seeds.insert(seeded_ty) {
                    state.expand_ty(seeded_ty, true);
                }
            }
            if state.worklist.is_empty() && new_roots.is_empty() && state.collected_tys.is_empty() {
                break;
            }

            if !state.worklist.is_empty() {
                self.drain_worklist(&mut state);
            }
            new_roots.sort_unstable_by_key(|d| (d.krate.as_u32(), d.index.as_u32()));
            for def_id in new_roots.drain(..) {
                let id_args = ty::GenericArgs::identity_for_item(tcx, def_id);
                state.enqueue_def(def_id, id_args);
                self.drain_worklist(&mut state);
            }

            let batch = std::mem::take(&mut state.collected_tys);
            if !batch.is_empty() {
                let mut bt_ctx = ItemTransCtx::new(owner_item_src.clone(), owner_item_id, self);
                bt_ctx.binding_levels.push(BindingLevel::new());
                bt_ctx.error_on_trait_proof_error = false;
                for mono_ty in batch {
                    if let Ok(front_ty) = bt_ctx.catch_sinto(span, &mono_ty)
                        && let Ok(ty) = bt_ctx.translate_ty(span, &front_ty)
                        && let TyKind::Adt(tref) = ty.kind()
                        && let front::TyKind::Adt(front::AdtTy { item })
                        | front::TyKind::Tuple(front::TupleTy { item })
                        | front::TyKind::Closure(front::ClosureTy { item }) = front_ty.kind()
                        && let tref = tref.clone().replace_regions(|| Region::Erased)
                        && !tref.type_info().mentions_unknown_trait_ref()
                        && !bt_ctx.monomorphic_layouts.contains_key(&tref)
                        && let Some(layout) = bt_ctx.translate_layout(span, item, None)
                    {
                        bt_ctx.monomorphic_layouts.insert(tref, layout);
                    }
                }
            }
            // Discard seeds pushed by `bt_ctx.translate_ty` above; only seeds from newly
            // translated items below can introduce unvisited types or roots.
            self.monomorphic_layout_tys.clear();

            while let Some(item_src) = self.items_to_translate.pop_front() {
                if self.processed.insert(item_src.clone()) {
                    self.translate_item(&item_src);
                }
            }
            self.sync_translated_items(&mut state, &mut new_roots);
        }
    }
}
