//! Transitive monomorphic layout collection for `--collect-instantiated-layouts`.
//!
//! During polymorphic translation, `record_monomorphic_layout` only observes concrete ADT/tuple
//! instantiations written directly inside monomorphic contexts. It misses instantiations formed
//! by substituting a generic body's types (e.g. `fn foo<T>() -> usize { size_of::<Option<T>>() };
//! foo::<&u8>()`).
//!
//! After the main translation queue finishes (while `tcx` is still live), this pass traverses the
//! monomorphically reachable call graph of translated bodies using `rustc`'s `ty::Instance`
//! resolution under an empty `ParamEnv` (`TypingMode::PostAnalysis`), and records the layout of
//! every concrete instantiation whose `TypeDecl` is already present in `ctx.translated`.

use std::collections::VecDeque;

use charon_lib::ast::*;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId as RDefId;
use rustc_middle::mir;
use rustc_middle::mir::visit::Visitor as _;
use rustc_middle::ty::{self, CallerBoundsIterator as _, TyCtxt, TypeVisitableExt as _};

use crate::frontend as front;
use crate::frontend::SInto as _;

use super::get_mir::get_mir_for_def_id_and_level;
use super::translate_crate::TransItemSource;
use super::translate_ctx::{ItemOrModuleId, ItemOrModuleKind, ItemTransCtx, TranslateCtx};
use super::translate_generics::BindingLevel;

const MAX_MONO_INSTANCES: usize = 100_000;
const MAX_ADT_RECURSION_DEPTH: usize = 4;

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

fn def_has_non_lt_params(tcx: TyCtxt<'_>, def_id: RDefId) -> bool {
    let mut cur = Some(def_id);
    while let Some(id) = cur {
        let generics = tcx.generics_of(id);
        if generics
            .own_params
            .iter()
            .any(|p| !matches!(p.kind, ty::GenericParamDefKind::Lifetime))
        {
            return true;
        }
        cur = generics.parent;
    }
    false
}

fn has_non_region_where_clauses(tcx: TyCtxt<'_>, def_id: RDefId) -> bool {
    tcx.param_env(def_id)
        .caller_bounds()
        .all_clauses_interned(tcx)
        .iter()
        .any(|clause| {
            !matches!(
                clause.kind().skip_binder(),
                ty::ClauseKind::RegionOutlives(_) | ty::ClauseKind::TypeOutlives(_)
            )
        })
}

struct CollectorState<'tcx> {
    tcx: TyCtxt<'tcx>,
    typing_env: ty::TypingEnv<'tcx>,
    translated_adt_defs: HashSet<RDefId>,
    translated_tuple_arities: HashSet<usize>,
    translated_body_defs: HashSet<RDefId>,
    worklist: VecDeque<ty::Instance<'tcx>>,
    visited_instances: HashSet<ty::Instance<'tcx>>,
    seen_tys: HashSet<ty::Ty<'tcx>>,
    expanded_by_value: HashSet<ty::Ty<'tcx>>,
    collected_tys: Vec<ty::Ty<'tcx>>,
}

impl<'tcx> CollectorState<'tcx> {
    fn is_trackable_ty(&self, ty: ty::Ty<'tcx>) -> bool {
        match ty.kind() {
            ty::Adt(adt, args) => {
                args.iter()
                    .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_)))
                    && self.translated_adt_defs.contains(&adt.did())
            }
            ty::Tuple(elems) => {
                !elems.is_empty() && self.translated_tuple_arities.contains(&elems.len())
            }
            ty::Closure(def_id, args) => {
                args.iter()
                    .any(|a| !matches!(a.kind(), ty::GenericArgKind::Lifetime(_)))
                    && self.translated_adt_defs.contains(def_id)
            }
            _ => false,
        }
    }

    fn enqueue_def(&mut self, def_id: RDefId, args: ty::GenericArgs<'tcx>) {
        if self.visited_instances.len() >= MAX_MONO_INSTANCES {
            return;
        }
        if !is_resolvable_instance_def_kind(self.tcx.def_kind(def_id)) {
            return;
        }
        let args = self.tcx.erase_and_anonymize_regions(args);
        if args.has_non_region_param()
            || args.has_escaping_bound_vars()
            || args.has_infer()
            || args.references_error()
        {
            return;
        }
        if args.len() != self.tcx.generics_of(def_id).count() {
            return;
        }
        if let Ok(Some(inst)) = ty::Instance::try_resolve(self.tcx, self.typing_env, def_id, args) {
            self.enqueue_instance(inst);
        }
    }

    fn enqueue_drop_of_ty(&mut self, ty: ty::Ty<'tcx>) {
        if let ty::Adt(adt, _) = ty.kind()
            && let Some(drop_fn) = adt.destructor(self.tcx).map(|d| d.did)
            && self.translated_body_defs.contains(&drop_fn)
            && let Some(drop_trait) = self.tcx.lang_items().drop_trait()
            && let Some(drop_method) = self
                .tcx
                .associated_items(drop_trait)
                .in_definition_order()
                .next()
                .map(|item| item.def_id)
        {
            // Resolve `<ty as Drop>::drop` so `Instance::try_resolve` computes the `impl Drop`
            // args (which can differ from the ADT's args, e.g. extra lifetime parameters).
            self.enqueue_def(drop_method, self.tcx.mk_args(&[ty.into()]));
        }
    }

    fn enqueue_instance(&mut self, inst: ty::Instance<'tcx>) {
        if self.visited_instances.len() >= MAX_MONO_INSTANCES {
            return;
        }
        let should_visit = match inst.def {
            ty::InstanceKind::Item(def_id) => {
                !self.tcx.is_foreign_item(def_id)
                    && self.tcx.intrinsic(def_id).is_none()
                    && (self.translated_body_defs.contains(&def_id)
                        || (def_id.is_local()
                            && matches!(
                                self.tcx.def_kind(def_id),
                                rustc_hir::def::DefKind::AnonConst
                                    | rustc_hir::def::DefKind::Closure
                            )))
            }
            _ => false,
        };
        if should_visit && self.visited_instances.insert(inst) {
            self.worklist.push_back(inst);
        }
    }

    fn normalize_mono_ty(&self, ty: ty::Ty<'tcx>) -> Option<ty::Ty<'tcx>> {
        let ty = self.tcx.erase_and_anonymize_regions(ty);
        if ty.has_non_region_param()
            || ty.has_escaping_bound_vars()
            || ty.has_infer()
            || ty.references_error()
        {
            return None;
        }
        let norm = front::substitute(self.tcx, self.typing_env, None, ty);
        let norm = self.tcx.erase_and_anonymize_regions(norm);
        if norm.has_non_region_param()
            || norm.has_escaping_bound_vars()
            || norm.has_infer()
            || norm.references_error()
        {
            return None;
        }
        Some(norm)
    }

    fn instantiate_ty(
        &self,
        args: ty::GenericArgs<'tcx>,
        ty: ty::Ty<'tcx>,
    ) -> Option<ty::Ty<'tcx>> {
        let inst = front::substitute(self.tcx, self.typing_env, Some(args), ty);
        self.normalize_mono_ty(inst)
    }

    fn record_ty_tree(&mut self, root_ty: ty::Ty<'tcx>) {
        if self.collected_tys.len() >= MAX_MONO_INSTANCES {
            return;
        }
        let mut ptr_ancestors = HashMap::default();
        self.expand_by_value(root_ty, &mut ptr_ancestors);
    }

    /// Recursively record `ty` and all of its embedded by-value fields without a depth cap,
    /// switching to `expand_behind_ptr` at indirection boundaries (`Ref`, `RawPtr`, `Box`, and
    /// ADT generic arguments).
    fn expand_by_value(&mut self, ty: ty::Ty<'tcx>, ptr_ancestors: &mut HashMap<RDefId, usize>) {
        let Some(ty) = self.normalize_mono_ty(ty) else {
            return;
        };
        match ty.kind() {
            ty::FnDef(def_id, args) => {
                let args = self.tcx.instantiate_bound_regions_with_erased(*args);
                self.enqueue_def(*def_id, args);
                for arg_ty in args.types() {
                    self.expand_behind_ptr(arg_ty, ptr_ancestors);
                }
            }
            ty::Closure(def_id, args) => {
                self.enqueue_def(*def_id, *args);
                if self.is_trackable_ty(ty) && self.seen_tys.insert(ty) {
                    self.collected_tys.push(ty);
                }
                if self.expanded_by_value.insert(ty) {
                    for upvar_ty in args.as_closure().upvar_tys() {
                        self.expand_by_value(upvar_ty, ptr_ancestors);
                    }
                }
            }
            ty::Array(elem, _) | ty::Slice(elem) | ty::Pat(elem, _) => {
                self.expand_by_value(*elem, ptr_ancestors);
            }
            ty::Tuple(elems) => {
                if self.is_trackable_ty(ty) && self.seen_tys.insert(ty) {
                    self.collected_tys.push(ty);
                }
                if self.expanded_by_value.insert(ty) {
                    for elem in *elems {
                        self.expand_by_value(elem, ptr_ancestors);
                    }
                }
            }
            ty::Ref(_, pointee, _) | ty::RawPtr(pointee, _) => {
                self.expand_behind_ptr(*pointee, ptr_ancestors);
            }
            ty::Adt(adt, args) => {
                if adt.is_box() {
                    if self.is_trackable_ty(ty) && self.seen_tys.insert(ty) {
                        self.collected_tys.push(ty);
                    }
                    self.expand_behind_ptr(args.type_at(0), ptr_ancestors);
                    for arg_ty in args.types().skip(1) {
                        self.expand_by_value(arg_ty, ptr_ancestors);
                    }
                } else if self.translated_adt_defs.contains(&adt.did()) {
                    if self.is_trackable_ty(ty) && self.seen_tys.insert(ty) {
                        self.collected_tys.push(ty);
                    }
                    if self.expanded_by_value.insert(ty) {
                        let field_tys: Vec<_> = adt
                            .all_fields()
                            .map(|f| f.ty(self.tcx, *args).skip_normalization())
                            .collect();
                        for fty in field_tys {
                            self.expand_by_value(fty, ptr_ancestors);
                        }
                        for arg_ty in args.types() {
                            self.expand_behind_ptr(arg_ty, ptr_ancestors);
                        }
                    }
                } else {
                    for arg_ty in args.types() {
                        self.expand_behind_ptr(arg_ty, ptr_ancestors);
                    }
                }
            }
            _ => {}
        }
    }

    /// Traverse types reachable behind an indirection (`&`, `*const`/`*mut`, `Box`, or ADT
    /// generic args), bounding polymorphic recursion with `MAX_ADT_RECURSION_DEPTH`.
    fn expand_behind_ptr(&mut self, ty: ty::Ty<'tcx>, ptr_ancestors: &mut HashMap<RDefId, usize>) {
        if self.collected_tys.len() >= MAX_MONO_INSTANCES {
            return;
        }
        let Some(ty) = self.normalize_mono_ty(ty) else {
            return;
        };
        match ty.kind() {
            ty::Adt(adt, args) => {
                if adt.is_box() {
                    if self.is_trackable_ty(ty) && self.seen_tys.insert(ty) {
                        self.collected_tys.push(ty);
                    }
                    self.expand_behind_ptr(args.type_at(0), ptr_ancestors);
                    for arg_ty in args.types().skip(1) {
                        self.expand_behind_ptr(arg_ty, ptr_ancestors);
                    }
                } else {
                    let depth = ptr_ancestors.get(&adt.did()).copied().unwrap_or(0);
                    if depth >= MAX_ADT_RECURSION_DEPTH {
                        return;
                    }
                    *ptr_ancestors.entry(adt.did()).or_insert(0) += 1;
                    self.expand_by_value(ty, ptr_ancestors);
                    if let Some(d) = ptr_ancestors.get_mut(&adt.did()) {
                        *d -= 1;
                    }
                }
            }
            ty::Ref(_, pointee, _)
            | ty::RawPtr(pointee, _)
            | ty::Slice(pointee)
            | ty::Array(pointee, _)
            | ty::Pat(pointee, _) => {
                self.expand_behind_ptr(*pointee, ptr_ancestors);
            }
            ty::Tuple(elems) => {
                if self.is_trackable_ty(ty) && self.seen_tys.insert(ty) {
                    self.collected_tys.push(ty);
                }
                for elem in *elems {
                    self.expand_behind_ptr(elem, ptr_ancestors);
                }
            }
            ty::Closure(..) | ty::FnDef(..) => {
                self.expand_by_value(ty, ptr_ancestors);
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

impl<'tcx> mir::visit::Visitor<'tcx> for MirLayoutVisitor<'_, '_, 'tcx> {
    fn visit_ty(&mut self, ty: ty::Ty<'tcx>, _ctx: mir::visit::TyContext) {
        if let Some(mono_ty) = self.state.instantiate_ty(self.args, ty) {
            self.state.record_ty_tree(mono_ty);
        }
    }

    fn visit_const_operand(&mut self, constant: &mir::ConstOperand<'tcx>, location: mir::Location) {
        self.super_const_operand(constant, location);
        if let mir::Const::Unevaluated(uv, _) = constant.const_ {
            let uv_args = front::substitute(
                self.state.tcx,
                self.state.typing_env,
                Some(self.args),
                uv.args,
            );
            let uv_args = self.state.tcx.erase_and_anonymize_regions(uv_args);
            if uv_args.has_non_region_param()
                || uv_args.has_escaping_bound_vars()
                || uv_args.has_infer()
                || uv_args.references_error()
            {
                return;
            }
            for arg in uv_args.types() {
                if let Some(mono_ty) = self.state.normalize_mono_ty(arg) {
                    self.state.record_ty_tree(mono_ty);
                }
            }
            if let Some(promoted) = uv.promoted {
                if uv_args.len() == self.state.tcx.generics_of(uv.def).count() {
                    let pbody = rustc_const_uneval::promoted_body(
                        self.state.tcx,
                        uv.def,
                        promoted,
                        Clone::clone,
                    );
                    self.state.visit_body(&pbody, uv_args);
                }
            } else {
                self.state.enqueue_def(uv.def, uv_args);
            }
        }
    }

    fn visit_terminator(&mut self, terminator: &mir::Terminator<'tcx>, location: mir::Location) {
        self.super_terminator(terminator, location);
        if let mir::TerminatorKind::Drop { place, .. } = &terminator.kind {
            let place_ty = place.ty(&self.body.local_decls, self.state.tcx).ty;
            if let Some(mono_ty) = self.state.instantiate_ty(self.args, place_ty) {
                self.state.record_ty_tree(mono_ty);
                self.state.enqueue_drop_of_ty(mono_ty);
            }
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
            let src_ty = operand.ty(&self.body.local_decls, self.state.tcx);
            let Some(mono_src) = self.state.instantiate_ty(self.args, src_ty) else {
                return;
            };
            let Some(mono_tgt) = self.state.instantiate_ty(self.args, *target_ty) else {
                return;
            };
            let src_pointee = mono_src.builtin_deref(true).unwrap_or(mono_src);
            let tgt_pointee = mono_tgt.builtin_deref(true).unwrap_or(mono_tgt);
            if let ty::Dynamic(preds, _) = tgt_pointee.kind()
                && let Some(principal) = preds.principal()
            {
                let poly_tref = principal.with_self_ty(self.state.tcx, src_pointee);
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
        }
    }
}

impl<'tcx> TranslateCtx<'tcx> {
    /// Walk the monomorphically reachable call graph of translated bodies and record concrete
    /// layouts for all reachable generic ADT/tuple instantiations.
    pub(crate) fn collect_transitive_monomorphic_layouts(&mut self) {
        let _guard = charon_lib::timing::scope("collect-transitive-mono-layouts");
        let tcx = self.tcx;
        let typing_env = ty::TypingEnv::new(ty::ParamEnv::empty(), ty::TypingMode::PostAnalysis);

        let mut translated_adt_defs = HashSet::default();
        let mut translated_tuple_arities = HashSet::default();
        for (tid, tdecl) in self.translated.type_decls.iter_enumerated() {
            if let Some(src) = self.reverse_id_map.get(&ItemId::Type(tid))
                && let Some(rdef_id) = src.def_id().as_real_def_id()
            {
                translated_adt_defs.insert(rdef_id);
            } else if !tdecl.generics.types.is_empty()
                && matches!(
                    tdecl.item_meta.name.as_slice_uninstantiated(),
                    [PathElem::Builtin(..)]
                )
            {
                translated_tuple_arities.insert(tdecl.generics.types.len());
            }
        }

        let mut translated_body_defs = HashSet::default();
        for (fid, fdecl) in self.translated.fun_decls.iter_enumerated() {
            if matches!(fdecl.body, Body::Unstructured(_) | Body::Structured(_))
                && let Some(src) = self.reverse_id_map.get(&ItemId::Fun(fid))
                && src.kind() == ItemOrModuleKind::Item(ItemKind::Fun)
                && let Some(rdef_id) = src.def_id().as_real_def_id()
                && is_resolvable_instance_def_kind(tcx.def_kind(rdef_id))
            {
                translated_body_defs.insert(rdef_id);
            }
        }
        for (gid, _) in self.translated.global_decls.iter_enumerated() {
            if let Some(src) = self.reverse_id_map.get(&ItemId::Global(gid))
                && src.kind() == ItemOrModuleKind::Item(ItemKind::Global)
                && let Some(rdef_id) = src.def_id().as_real_def_id()
                && is_resolvable_instance_def_kind(tcx.def_kind(rdef_id))
            {
                translated_body_defs.insert(rdef_id);
            }
        }

        let mut roots: Vec<RDefId> = translated_body_defs
            .iter()
            .copied()
            .filter(|&def_id| {
                !def_has_non_lt_params(tcx, def_id) && !has_non_region_where_clauses(tcx, def_id)
            })
            .collect();
        roots.sort_unstable_by_key(|d| (d.krate.as_u32(), d.index.as_u32()));

        let mut state = CollectorState {
            tcx,
            typing_env,
            translated_adt_defs,
            translated_tuple_arities,
            translated_body_defs,
            worklist: VecDeque::new(),
            visited_instances: HashSet::default(),
            seen_tys: HashSet::default(),
            expanded_by_value: HashSet::default(),
            collected_tys: Vec::new(),
        };

        for &def_id in &roots {
            let id_args = ty::GenericArgs::identity_for_item(tcx, def_id);
            state.enqueue_def(def_id, id_args);
        }

        let mut mono_adts: Vec<RDefId> = state
            .translated_adt_defs
            .iter()
            .copied()
            .filter(|&def_id| {
                matches!(
                    tcx.def_kind(def_id),
                    DefKind::Struct | DefKind::Enum | DefKind::Union
                ) && !def_has_non_lt_params(tcx, def_id)
                    && !has_non_region_where_clauses(tcx, def_id)
            })
            .collect();
        mono_adts.sort_unstable_by_key(|d| (d.krate.as_u32(), d.index.as_u32()));
        for &adt_def_id in &mono_adts {
            let adt_ty = tcx
                .type_of(adt_def_id)
                .instantiate_identity()
                .skip_normalization();
            if let Some(mono_ty) = state.normalize_mono_ty(adt_ty) {
                state.record_ty_tree(mono_ty);
            }
        }

        for seeded_ty in std::mem::take(&mut self.monomorphic_layout_tys) {
            if let Some(mono_ty) = state.normalize_mono_ty(seeded_ty) {
                state.record_ty_tree(mono_ty);
            }
        }

        let mir_level = self.options.mir_level;
        while let Some(inst) = state.worklist.pop_front() {
            let def_id = inst.def_id();
            let front_def_id: front::DefId = def_id.sinto(&self.frontend_state);
            if let Some(body) = get_mir_for_def_id_and_level(tcx, &front_def_id, mir_level) {
                state.visit_body(&body, inst.args);
            }
        }

        if state.collected_tys.is_empty() {
            return;
        }

        // Use a monomorphic root item with no non-region `where` clauses as the frontend owner
        // (`CRATE_DEF_ID` is a `Mod` and panics `tcx.generics_of` under `--precise-drops`).
        let Some(&owner_rdef_id) = roots.first().or_else(|| mono_adts.first()) else {
            return;
        };
        let owner_def_id: front::DefId = owner_rdef_id.sinto(&self.frontend_state);
        let item_src = TransItemSource::polymorphic(&owner_def_id);
        let item_id = self
            .id_map
            .get(&item_src)
            .copied()
            .map(ItemOrModuleId::Item)
            .unwrap_or(ItemOrModuleId::Module(owner_rdef_id));
        let span = Span::dummy();

        let mut bt_ctx = ItemTransCtx::new(item_src, item_id, self);
        bt_ctx.binding_levels.push(BindingLevel::new());
        bt_ctx.recording_mono_layouts = true;
        bt_ctx.error_on_trait_proof_error = false;
        for mono_ty in state.collected_tys {
            if let Ok(front_ty) = bt_ctx.catch_sinto(span, &mono_ty)
                && let Ok(ty) = bt_ctx.translate_ty(span, &front_ty)
            {
                bt_ctx.record_monomorphic_layout(span, &front_ty, &ty);
            }
        }
    }
}
