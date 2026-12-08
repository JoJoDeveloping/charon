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

use std::collections::VecDeque;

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

const MAX_MONO_INSTANCES: usize = 100_000;
const MAX_DROP_TY_NODES: usize = 4_096;

/// Non-deduplicating type-tree size check (`ty.walk()` deduplicates shared subtrees, so an
/// exponential tuple DAG like `GrowBox<((u8, u8), ...)>` looks small to `ty.walk()` but blows up
/// `erase_free_regions` and rustc's `needs_drop_components`).
fn ty_tree_exceeds(ty: ty::Ty<'_>, budget: &mut usize) -> bool {
    if *budget == 0 {
        return true;
    }
    *budget -= 1;
    match ty.kind() {
        ty::Tuple(elems) => elems.iter().any(|t| ty_tree_exceeds(t, budget)),
        ty::Adt(_, args) | ty::Closure(_, args) => args.types().any(|t| ty_tree_exceeds(t, budget)),
        ty::Array(elem, _)
        | ty::Slice(elem)
        | ty::Pat(elem, _)
        | ty::Ref(_, elem, _)
        | ty::RawPtr(elem, _) => ty_tree_exceeds(*elem, budget),
        _ => false,
    }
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
    worklist: VecDeque<ty::Instance<'tcx>>,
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
    fn normalize_mono_ty(&self, ty: ty::Ty<'tcx>) -> ty::Ty<'tcx> {
        debug_assert!(!ty.has_non_region_param());
        erase_and_norm(
            self.tcx,
            self.typing_env,
            ty::set_aliases_to_non_rigid(self.tcx, ty),
        )
    }

    fn enqueue_def(&mut self, def_id: RDefId, args: ty::GenericArgs<'tcx>) {
        if self.visited_instances.len() >= MAX_MONO_INSTANCES
            || !is_resolvable_instance_def_kind(self.tcx.def_kind(def_id))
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
            if !self.tcx.recursion_limit().value_within_limit(depth)
                || self.visited_drop_tys.len() >= MAX_MONO_INSTANCES
                || ty_tree_exceeds(ty, &mut { MAX_DROP_TY_NODES })
            {
                continue;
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
                    if let Some(destructor) = adt.destructor(self.tcx)
                        && self.translated_body_defs.contains(&destructor.did)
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
        if self.visited_instances.len() >= MAX_MONO_INSTANCES {
            return;
        }
        let should_visit = match inst.def {
            ty::InstanceKind::Item(def_id) => {
                !self.tcx.is_foreign_item(def_id)
                    && (self.translated_body_defs.contains(&def_id)
                        // Inline `const { ... }` blocks are inlined into their enclosing Charon
                        // bodies rather than appearing in `global_decls`.
                        || matches!(self.tcx.def_kind(def_id), DefKind::AnonConst))
            }
            _ => false,
        };
        if should_visit && self.visited_instances.insert(inst) {
            self.worklist.push_back(inst);
        }
    }

    /// Unwrap pointer / `CoerceUnsized` smart-pointer layers and walk struct tails in lockstep to
    /// find the concrete source tail and `dyn Trait` target tail of an unsizing coercion.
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
        if self.collected_tys.len() >= MAX_MONO_INSTANCES {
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
                    && self.translated_adt_defs.contains_key(def_id)
                    && args
                        .as_closure()
                        .parent_args()
                        .iter()
                        .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_)))
                {
                    self.collected_tys.push(ty);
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
                    None => false,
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
    fn subst<T: ty::TypeFoldable<TyCtxt<'tcx>> + Copy>(&self, value: T) -> T {
        let value = ty::EarlyBinder::bind(self.state.tcx, value)
            .instantiate(self.state.tcx, self.args)
            .skip_normalization();
        erase_and_norm(
            self.state.tcx,
            self.state.typing_env,
            ty::set_aliases_to_non_rigid(self.state.tcx, value),
        )
    }
}

impl<'tcx> mir::visit::Visitor<'tcx> for MirLayoutVisitor<'_, '_, 'tcx> {
    fn visit_ty(&mut self, ty: ty::Ty<'tcx>, _ctx: mir::visit::TyContext) {
        let mono_ty = self.subst(ty);
        self.state.expand_ty(mono_ty, true);
    }

    fn visit_const_operand(&mut self, constant: &mir::ConstOperand<'tcx>, location: mir::Location) {
        self.super_const_operand(constant, location);
        if let mir::Const::Unevaluated(uv, _) = constant.const_ {
            let uv_args = self.subst(uv.args);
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
        if let mir::TerminatorKind::Drop { place, .. } = &terminator.kind {
            let mono_ty = self.subst(place.ty(&self.body.local_decls, self.state.tcx).ty);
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
        {
            let mono_src = self.subst(operand.ty(&self.body.local_decls, self.state.tcx));
            let mono_tgt = self.subst(*target_ty);
            if let Some((src_tail, tgt_tail)) = self.state.unsized_dyn_tail(mono_src, mono_tgt)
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
}

impl<'tcx> TranslateCtx<'tcx> {
    pub(crate) fn collect_transitive_monomorphic_layouts(&mut self) {
        let _guard = charon_lib::timing::scope("collect-transitive-mono-layouts");
        let tcx = self.tcx;
        let typing_env = ty::TypingEnv::new(ty::ParamEnv::empty(), ty::TypingMode::PostAnalysis);
        let owner_rdef_id = rustc_span::def_id::CRATE_DEF_ID.to_def_id();
        let owner_def_id: front::DefId = owner_rdef_id.sinto(&self.frontend_state);
        let owner_item_src = TransItemSource::polymorphic(&owner_def_id);
        let owner_item_id = ItemOrModuleId::Module(owner_rdef_id);
        let span = Span::dummy();

        let mut all_seeds = Vec::new();
        let mut seen_seeds = HashSet::default();
        for ty in std::mem::take(&mut self.monomorphic_layout_tys) {
            if seen_seeds.insert(ty) {
                all_seeds.push(ty);
            }
        }
        let mut recorded_rustc_tys: HashSet<ty::Ty<'tcx>> = HashSet::default();

        loop {
            let mut translated_adt_defs = HashMap::default();
            for (tid, tdecl) in self.translated.type_decls.iter_enumerated() {
                if let Some(src) = self.reverse_id_map.get(&ItemId::Type(tid))
                    && let Some(rdef_id) = src.def_id().as_real_def_id()
                {
                    let is_transparent = matches!(
                        tdecl.kind,
                        TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_) | TypeDeclKind::Union(_)
                    );
                    translated_adt_defs.insert(rdef_id, is_transparent);
                }
            }

            let mut translated_body_defs = HashSet::default();
            for (fid, fdecl) in self.translated.fun_decls.iter_enumerated() {
                if matches!(fdecl.body, Body::Unstructured(_) | Body::Structured(_))
                    && let Some(src) = self.reverse_id_map.get(&ItemId::Fun(fid))
                {
                    if let Some(rdef_id) = src.def_id().as_real_def_id()
                        && is_resolvable_instance_def_kind(tcx.def_kind(rdef_id))
                    {
                        translated_body_defs.insert(rdef_id);
                    } else if let Some(rdef_id) = src.def_id().derived_base().as_real_def_id()
                        && matches!(tcx.def_kind(rdef_id), DefKind::Closure)
                    {
                        translated_body_defs.insert(rdef_id);
                    }
                }
            }
            for (gid, gdecl) in self.translated.global_decls.iter_enumerated() {
                if gdecl.item_meta.opacity.is_transparent()
                    && let Some(src) = self.reverse_id_map.get(&ItemId::Global(gid))
                    && let Some(rdef_id) = src.def_id().as_real_def_id()
                    && is_resolvable_instance_def_kind(tcx.def_kind(rdef_id))
                {
                    translated_body_defs.insert(rdef_id);
                }
            }

            // Seed monomorphic roots: translated non-closure bodies with no non-lifetime generic
            // parameters and no non-region `where` clauses (clauses like `where u8: Tr<A = u64>`
            // can alter layouts).
            let mut roots: Vec<RDefId> = translated_body_defs
                .iter()
                .copied()
                .filter(|&def_id| {
                    !matches!(tcx.def_kind(def_id), DefKind::Closure)
                        && !tcx.generics_of(def_id).requires_monomorphization(tcx)
                        && !tcx
                            .param_env(def_id)
                            .caller_bounds()
                            .all_clauses_interned(tcx)
                            .iter()
                            .any(|clause| {
                                !matches!(
                                    clause.kind().skip_binder(),
                                    ty::ClauseKind::RegionOutlives(_)
                                        | ty::ClauseKind::TypeOutlives(_)
                                )
                            })
                })
                .collect();
            roots.sort_unstable_by_key(|d| (d.krate.as_u32(), d.index.as_u32()));

            let mut state = CollectorState {
                tcx,
                typing_env,
                translated_adt_defs,
                translated_body_defs,
                worklist: VecDeque::new(),
                visited_instances: HashSet::default(),
                visited_drop_tys: HashSet::default(),
                expanded_with_ptrs: HashSet::default(),
                expanded_by_value: HashSet::default(),
                collected_tys: Vec::new(),
            };

            // First expand concrete types observed syntactically during translation (preserving
            // translation order and covering polymorphic items / signatures / monomorphic ADT
            // fields).
            for &seeded_ty in &all_seeds {
                state.expand_ty(seeded_ty, true);
            }

            for &def_id in &roots {
                let id_args = ty::GenericArgs::identity_for_item(tcx, def_id);
                state.enqueue_def(def_id, id_args);
            }
            while let Some(inst) = state.worklist.pop_front() {
                let def_id = inst.def_id();
                let front_def_id: front::DefId = def_id.sinto(&self.frontend_state);
                if let Some(body) = get_mir_for_def_id(tcx, &front_def_id) {
                    state.visit_body(&body, inst.args);
                }
            }

            if !state.collected_tys.is_empty() {
                let mut bt_ctx = ItemTransCtx::new(owner_item_src.clone(), owner_item_id, self);
                bt_ctx.binding_levels.push(BindingLevel::new());
                bt_ctx.error_on_trait_proof_error = false;
                for mono_ty in state.collected_tys {
                    if !recorded_rustc_tys.insert(mono_ty) {
                        continue;
                    }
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
            // translated items below matter for another fixpoint pass.
            self.monomorphic_layout_tys.clear();

            let prev_type_count = self.translated.type_decls.elem_count();
            let mut translated_new_body = false;
            while let Some(item_src) = self.items_to_translate.pop_front() {
                if self.processed.insert(item_src.clone()) {
                    self.translate_item(&item_src);
                    match self.id_map.get(&item_src) {
                        Some(&ItemId::Fun(fid))
                            if let Some(fdecl) = self.translated.fun_decls.get(fid)
                                && matches!(
                                    fdecl.body,
                                    Body::Unstructured(_) | Body::Structured(_)
                                ) =>
                        {
                            translated_new_body = true;
                        }
                        Some(&ItemId::Global(gid))
                            if let Some(gdecl) = self.translated.global_decls.get(gid)
                                && gdecl.item_meta.opacity.is_transparent() =>
                        {
                            translated_new_body = true;
                        }
                        _ => {}
                    }
                }
            }

            let mut has_new_seeds = false;
            for ty in std::mem::take(&mut self.monomorphic_layout_tys) {
                if seen_seeds.insert(ty) {
                    all_seeds.push(ty);
                    has_new_seeds = true;
                }
            }
            if !has_new_seeds
                && !translated_new_body
                && self.translated.type_decls.elem_count() == prev_type_count
            {
                break;
            }
        }
    }
}
