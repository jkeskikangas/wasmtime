use crate::frame::{DefinedLocals, Frame};
use crate::isa::x64::masm::MacroAssembler as X64Masm;
use crate::isa::{Builder, TargetIsa};
use crate::masm::MacroAssembler;
use crate::reg::Reg;
use crate::regalloc::RegAlloc;
use crate::stack::Stack;
use crate::{
    Result,
    abi::{ABI, wasm_sig},
    codegen::{BuiltinFunctions, CodeGen, CodeGenContext, FuncEnv, TypeConverter},
};
use cranelift_codegen::settings::{self, Flags};
use cranelift_codegen::{MachBufferFinalized, isa::x64::settings as x64_settings};
use cranelift_codegen::{MachTextSectionBuilder, TextSectionBuilder};
use smallvec::{SmallVec, smallvec};
use target_lexicon::Triple;
use wasmparser::{BinaryReader, FuncValidator, FunctionBody, OperatorsReader, ValidatorResources};
use wasmtime_cranelift::CompiledFunction;
use wasmtime_environ::{
    MemoryIndex, MemoryKind, MemoryTunables, ModuleTranslation, ModuleTypesBuilder, Tunables,
    VMOffsets, WasmFuncType, WasmValType,
};

use self::regs::{fpr_bit_set, gpr_bit_set};

mod abi;
mod address;
mod asm;
mod masm;
// Not all the fpr and gpr constructors are used at the moment;
// in that sense, this directive is a temporary measure to avoid
// dead code warnings.
#[expect(dead_code, reason = "not everything used yet, will be in the future")]
mod regs;

/// Create an ISA builder.
pub(crate) fn isa_builder(triple: Triple) -> Builder {
    Builder::new(
        triple,
        x64_settings::builder(),
        |triple, shared_flags, settings| {
            // TODO: Once enabling/disabling flags is allowed, and once features like SIMD are supported
            // ensure compatibility between shared flags and ISA flags.
            let isa_flags = x64_settings::Flags::new(&shared_flags, settings);
            let isa = X64::new(triple, shared_flags, isa_flags);
            Ok(Box::new(isa))
        },
    )
}

/// x64 ISA.
pub(crate) struct X64 {
    /// The target triple.
    triple: Triple,
    /// ISA specific flags.
    isa_flags: x64_settings::Flags,
    /// Shared flags.
    shared_flags: Flags,
}

impl X64 {
    /// Create a x64 ISA.
    pub fn new(triple: Triple, shared_flags: Flags, isa_flags: x64_settings::Flags) -> Self {
        Self {
            isa_flags,
            shared_flags,
            triple,
        }
    }
}

impl TargetIsa for X64 {
    fn name(&self) -> &'static str {
        "x64"
    }

    fn triple(&self) -> &Triple {
        &self.triple
    }

    fn flags(&self) -> &settings::Flags {
        &self.shared_flags
    }

    fn isa_flags(&self) -> Vec<settings::Value> {
        self.isa_flags.iter().collect()
    }

    fn compile_function(
        &self,
        sig: &WasmFuncType,
        body: &FunctionBody,
        translation: &ModuleTranslation,
        types: &ModuleTypesBuilder,
        builtins: &mut BuiltinFunctions,
        validator: &mut FuncValidator<ValidatorResources>,
        tunables: &Tunables,
    ) -> Result<(CompiledFunction, bool)> {
        let pointer_bytes = self.pointer_bytes();
        let vmoffsets = VMOffsets::new(pointer_bytes, &translation.module);

        let mut body = body.get_binary_reader();
        let mut masm = X64Masm::new(
            pointer_bytes,
            self.shared_flags.clone(),
            self.isa_flags.clone(),
        )?;
        let stack = Stack::new();

        let abi_sig = wasm_sig::<abi::X64ABI>(sig)?;

        let mut env = FuncEnv::new(
            &vmoffsets,
            translation,
            types,
            builtins,
            self,
            abi::X64ABI::ptr_type(),
        );
        let type_converter = TypeConverter::new(env.translation, env.types);
        let defined_locals =
            DefinedLocals::new::<abi::X64ABI>(&type_converter, &mut body, validator)?;
        let mut frame = Frame::new::<abi::X64ABI>(&abi_sig, &defined_locals)?;
        let mut gpr = gpr_bit_set();
        let mut fpr = fpr_bit_set();
        let (can_cache_mem0, mem0_imported) = if !env.translation.module.memories.is_empty() {
            let heap = env.resolve_heap(MemoryIndex::from_u32(0));
            let memory_tunables = MemoryTunables::new(tunables, MemoryKind::LinearMemory);
            let ok = heap.index_type() == WasmValType::I32
                && heap
                    .memory
                    .can_elide_bounds_check(&memory_tunables, env.page_size_log2);
            (ok, heap.import_from.is_some())
        } else {
            (false, false)
        };
        let (mem0_base_reg, pinned, local_get_counts, zero_init_locals) = select_pinned_regs(
            &frame,
            body.clone(),
            translation,
            types,
            &[regs::rbx(), regs::r12(), regs::r13(), regs::r15()],
            &[regs::xmm11(), regs::xmm12(), regs::xmm13(), regs::xmm14()],
            can_cache_mem0,
            mem0_imported,
        );
        if let Some(reg) = mem0_base_reg {
            gpr.reserve(reg);
        }
        for &(_, reg, _) in &pinned {
            if reg.is_int() {
                gpr.reserve(reg);
            } else {
                fpr.reserve(reg);
            }
        }
        frame.set_mem0_base_reg(mem0_base_reg);
        frame.set_pinned_locals(pinned);
        frame.set_local_get_counts(local_get_counts);
        frame.set_zero_init_locals(zero_init_locals);
        let regalloc = RegAlloc::from(gpr, fpr);
        let codegen_context = CodeGenContext::new(regalloc, stack, frame, &vmoffsets);
        let codegen = CodeGen::new(
            tunables,
            &mut masm,
            codegen_context,
            env,
            abi_sig,
            validator.features(),
        )?;

        let mut body_codegen = codegen.emit_prologue()?;

        body_codegen.emit(body, validator)?;
        let needs_gc_heap = body_codegen.needs_gc_heap;
        let base = body_codegen.source_location.base;

        let names = body_codegen.env.take_name_map();
        Ok((
            CompiledFunction::new(masm.finalize(base)?, names, self.function_alignment()),
            needs_gc_heap,
        ))
    }

    fn text_section_builder(&self, num_funcs: usize) -> Box<dyn TextSectionBuilder> {
        Box::new(MachTextSectionBuilder::<cranelift_codegen::isa::x64::Inst>::new(num_funcs))
    }

    fn function_alignment(&self) -> u32 {
        // See `cranelift_codegen`'s value of this for more information.
        16
    }

    fn emit_unwind_info(
        &self,
        buffer: &MachBufferFinalized,
        kind: cranelift_codegen::isa::unwind::UnwindInfoKind,
    ) -> Result<Option<cranelift_codegen::isa::unwind::UnwindInfo>> {
        Ok(cranelift_codegen::isa::x64::emit_unwind_info(buffer, kind)?)
    }

    fn create_systemv_cie(&self) -> Option<gimli::write::CommonInformationEntry> {
        Some(cranelift_codegen::isa::x64::create_cie())
    }

    fn page_size_align_log2(&self) -> u8 {
        12
    }
}

/// Fast single-pass frequency scan selecting an optional `mem0` base-pointer
/// register and hot `i32`/`i64` (GPR) and `f32`/`f64` (XMM) Wasm locals to pin
/// in dedicated registers for this function.
fn select_pinned_regs(
    frame: &Frame<crate::codegen::Prologue>,
    body: BinaryReader<'_>,
    translation: &ModuleTranslation<'_>,
    types: &ModuleTypesBuilder,
    candidate_gprs: &[Reg],
    candidate_fprs: &[Reg],
    can_cache_mem0: bool,
    mem0_imported: bool,
) -> (
    Option<Reg>,
    SmallVec<[(u32, Reg, WasmValType); 8]>,
    SmallVec<[u8; 64]>,
    Option<SmallVec<[u32; 16]>>,
) {
    let num_locals = frame.wasm_locals_len();
    if (candidate_gprs.is_empty() && candidate_fprs.is_empty())
        || (num_locals == 0 && !can_cache_mem0)
    {
        return (None, SmallVec::new(), SmallVec::new(), None);
    }

    let num_params = frame.num_wasm_params() as usize;
    let scores: SmallVec<[u32; 32]> = smallvec![0u32; num_locals];
    let get_counts: SmallVec<[u8; 64]> = smallvec![0u8; num_locals];
    // Definite-assignment tracking: `assigned_depth[i] <= ctrl_depth` means
    // local `i` has definitely been written on every path reaching the current
    // point. Parameters are assigned at entry (`0`); defined locals start
    // unassigned (`u16::MAX`).
    let mut assigned_depth: SmallVec<[u16; 64]> = smallvec![u16::MAX; num_locals];
    for d in &mut assigned_depth[..num_params.min(num_locals)] {
        *d = 0;
    }
    let mut needs_zero: SmallVec<[bool; 64]> = smallvec![false; num_locals];
    // Always zero-initialize non-scalar (GC/reference) defined locals so stack
    // maps never observe uninitialized slots.
    for idx in num_params..num_locals {
        let ty = frame.get_wasm_local_prologue(idx as u32).ty;
        if !matches!(
            ty,
            WasmValType::I32
                | WasmValType::I64
                | WasmValType::F32
                | WasmValType::F64
                | WasmValType::V128
        ) {
            needs_zero[idx] = true;
        }
    }
    let assigned_undo: SmallVec<[u32; 64]> = SmallVec::new();
    let undo_marks: SmallVec<[usize; 32]> = SmallVec::new();
    let ctrl_depth: u16 = 0;

    let loop_stack: SmallVec<[bool; 32]> = SmallVec::new();
    let loop_depth: u32 = 0;
    let call_weight: u32 = 0;
    let mem0_weight: u32 = 0;

    struct PreScan<'t> {
        translation: &'t ModuleTranslation<'t>,
        types: &'t ModuleTypesBuilder,
        scores: SmallVec<[u32; 32]>,
        get_counts: SmallVec<[u8; 64]>,
        assigned_depth: SmallVec<[u16; 64]>,
        needs_zero: SmallVec<[bool; 64]>,
        assigned_undo: SmallVec<[u32; 64]>,
        undo_marks: SmallVec<[usize; 32]>,
        ctrl_depth: u16,
        loop_stack: SmallVec<[bool; 32]>,
        loop_depth: u32,
        call_weight: u32,
        mem0_weight: u32,
        max_call_gprs_needed: usize,
        can_cache_mem0: bool,
        aborted: bool,
    }

    impl<'t> PreScan<'t> {
        #[inline(always)]
        fn weight(&self) -> u32 {
            1u32 << self.loop_depth.min(4)
        }
        #[inline(always)]
        fn record_mem(&mut self, memarg: wasmparser::MemArg) {
            if self.can_cache_mem0 && matches!(memarg.target, wasmparser::MemArgTarget::Memory(0)) {
                self.mem0_weight = self.mem0_weight.saturating_add(self.weight());
            }
        }
        #[inline(always)]
        fn record_call(&mut self) {
            self.call_weight = self.call_weight.saturating_add(self.weight());
        }
        #[inline(always)]
        fn sig_gprs_for_func_ty(&self, ty: &wasmtime_environ::WasmFuncType) -> usize {
            let gpr_args = ty
                .params()
                .iter()
                .filter(|t| !matches!(t, WasmValType::F32 | WasmValType::F64 | WasmValType::V128))
                .count();
            let multi_res = usize::from(ty.results().len() > 1);
            let ret_gpr = usize::from(
                ty.results()
                    .iter()
                    .any(|t| !matches!(t, WasmValType::F32 | WasmValType::F64 | WasmValType::V128)),
            );
            // `ABISig::regs` is `params.regs ∪ results.regs`: up to 6 SysV GPR
            // param regs (`rdi, rsi, rdx, rcx, r8, r9`) plus 1 GPR result (`rax`).
            (2 + gpr_args + multi_res).min(6) + ret_gpr
        }
        #[inline(always)]
        fn record_direct_call(&mut self, func_index: u32) {
            self.record_call();
            let fidx = wasmtime_environ::FuncIndex::from_u32(func_index);
            if self.translation.module.is_imported_function(fidx) {
                if let Some(sig) = self.translation.module.functions.get(fidx) {
                    let ty = self.types[sig.signature.unwrap_module_type_index()].unwrap_func();
                    // `lower_import` reserves `sig.regs` + `callee` + `callee_vmctx`.
                    let needed = self.sig_gprs_for_func_ty(ty) + 2;
                    if needed > self.max_call_gprs_needed {
                        self.max_call_gprs_needed = needed;
                    }
                } else {
                    self.max_call_gprs_needed = self.max_call_gprs_needed.max(9);
                }
            }
        }
        #[inline(always)]
        fn record_indirect_call(&mut self, type_index: u32) {
            self.record_call();
            if let Some(sig) = self
                .translation
                .module
                .types
                .get(wasmtime_environ::TypeIndex::from_u32(type_index))
            {
                let ty = self.types[sig.unwrap_module_type_index()].unwrap_func();
                // `lower_funcref` reserves `sig.regs` + `funcref_ptr` + `funcref` + `callee_vmctx`.
                let needed = self.sig_gprs_for_func_ty(ty) + 3;
                if needed > self.max_call_gprs_needed {
                    self.max_call_gprs_needed = needed;
                }
            } else {
                self.max_call_gprs_needed = self.max_call_gprs_needed.max(10);
            }
        }
        #[inline(always)]
        fn record_local_set(&mut self, local_index: u32) {
            let idx = local_index as usize;
            if let Some(d) = self.assigned_depth.get_mut(idx) {
                if *d == u16::MAX && self.ctrl_depth < u16::MAX {
                    *d = self.ctrl_depth;
                    self.assigned_undo.push(local_index);
                }
            }
            let w = self.weight();
            if let Some(s) = self.scores.get_mut(idx) {
                *s = s.saturating_add(w);
            }
        }
    }

    macro_rules! prescan_visit_op {
        (TryTable $visit:ident $($arg:ident : $argty:ty)*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) { self.aborted = true; }
        };
        (Loop $visit:ident $($arg:ident : $argty:ty)*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) {
                self.loop_stack.push(true);
                self.loop_depth += 1;
                self.undo_marks.push(self.assigned_undo.len());
                self.ctrl_depth = self.ctrl_depth.saturating_add(1);
            }
        };
        (Block $visit:ident $($arg:ident : $argty:ty)*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) {
                self.loop_stack.push(false);
                self.undo_marks.push(self.assigned_undo.len());
                self.ctrl_depth = self.ctrl_depth.saturating_add(1);
            }
        };
        (If $visit:ident $($arg:ident : $argty:ty)*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) {
                self.loop_stack.push(false);
                self.undo_marks.push(self.assigned_undo.len());
                self.ctrl_depth = self.ctrl_depth.saturating_add(1);
            }
        };
        (Else $visit:ident $($arg:ident : $argty:ty)*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) {
                let mark = self.undo_marks.last().copied().unwrap_or(0);
                while self.assigned_undo.len() > mark {
                    let idx = self.assigned_undo.pop().unwrap() as usize;
                    self.assigned_depth[idx] = u16::MAX;
                }
            }
        };
        (End $visit:ident $($arg:ident : $argty:ty)*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) {
                if self.loop_stack.pop() == Some(true) {
                    self.loop_depth = self.loop_depth.saturating_sub(1);
                }
                if let Some(mark) = self.undo_marks.pop() {
                    while self.assigned_undo.len() > mark {
                        let idx = self.assigned_undo.pop().unwrap() as usize;
                        self.assigned_depth[idx] = u16::MAX;
                    }
                }
                self.ctrl_depth = self.ctrl_depth.saturating_sub(1);
            }
        };
        (LocalGet $visit:ident $arg:ident : $argty:ty) => {
            #[inline(always)]
            fn $visit(&mut self, local_index: $argty) {
                let idx = local_index as usize;
                if let Some(&d) = self.assigned_depth.get(idx) {
                    if d > self.ctrl_depth {
                        self.needs_zero[idx] = true;
                    }
                }
                if let Some(c) = self.get_counts.get_mut(idx) {
                    *c = c.saturating_add(1).min(2);
                }
                let w = self.weight();
                if let Some(s) = self.scores.get_mut(idx) {
                    *s = s.saturating_add(w);
                }
            }
        };
        (LocalSet $visit:ident $arg:ident : $argty:ty) => {
            #[inline(always)]
            fn $visit(&mut self, local_index: $argty) { self.record_local_set(local_index); }
        };
        (LocalTee $visit:ident $arg:ident : $argty:ty) => {
            #[inline(always)]
            fn $visit(&mut self, local_index: $argty) { self.record_local_set(local_index); }
        };
        (I32Load $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (F32Load $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (F64Load $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Load8S $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Load8U $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Load16S $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Load16U $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load8S $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load8U $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load16S $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load16U $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load32S $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Load32U $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Store $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Store $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (F32Store $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (F64Store $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Store8 $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I32Store16 $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Store8 $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Store16 $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (I64Store32 $visit:ident $arg:ident : $argty:ty) => { #[inline(always)] fn $visit(&mut self, m: $argty) { self.record_mem(m); } };
        (CallIndirect $visit:ident $t_idx:ident : $t_ty:ty, $tbl_idx:ident : $tbl_ty:ty) => {
            #[inline(always)]
            fn $visit(&mut self, type_index: $t_ty, _: $tbl_ty) {
                self.record_indirect_call(type_index);
            }
        };
        (ReturnCallIndirect $visit:ident $t_idx:ident : $t_ty:ty, $tbl_idx:ident : $tbl_ty:ty) => {
            #[inline(always)]
            fn $visit(&mut self, type_index: $t_ty, _: $tbl_ty) {
                self.record_indirect_call(type_index);
            }
        };
        (Call $visit:ident $f_idx:ident : $f_ty:ty) => { #[inline(always)] fn $visit(&mut self, func_index: $f_ty) { self.record_direct_call(func_index); } };
        (ReturnCall $visit:ident $f_idx:ident : $f_ty:ty) => { #[inline(always)] fn $visit(&mut self, func_index: $f_ty) { self.record_direct_call(func_index); } };
        (MemoryGrow $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (TableGrow $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (TableGet $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (MemoryCopy $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (MemoryFill $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (MemoryInit $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (TableCopy $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (TableFill $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        (TableInit $visit:ident $($arg:ident : $argty:ty),*) => { #[inline(always)] fn $visit(&mut self $(, _: $argty)*) { self.record_call(); } };
        ($other:ident $visit:ident $($arg:ident : $argty:ty),*) => {
            #[inline(always)]
            fn $visit(&mut self $(, _: $argty)*) {}
        };
    }

    macro_rules! impl_prescan_visit {
        ($( @$proposal:ident $op:ident $({ $($arg:ident: $argty:ty),* })? => $visit:ident $ann:tt)*) => {
            $(prescan_visit_op!($op $visit $($($arg: $argty),*)?);)*
        };
    }

    impl<'a, 't> wasmparser::VisitOperator<'a> for PreScan<'t> {
        type Output = ();
        fn simd_visitor(
            &mut self,
        ) -> Option<&mut dyn wasmparser::VisitSimdOperator<'a, Output = ()>> {
            Some(self)
        }
        wasmparser::for_each_visit_operator!(impl_prescan_visit);
    }

    impl<'a, 't> wasmparser::VisitSimdOperator<'a> for PreScan<'t> {
        wasmparser::for_each_visit_simd_operator!(impl_prescan_visit);
    }

    let mut scan = PreScan {
        translation,
        types,
        scores,
        get_counts,
        assigned_depth,
        needs_zero,
        assigned_undo,
        undo_marks,
        ctrl_depth,
        loop_stack,
        loop_depth,
        call_weight,
        mem0_weight,
        max_call_gprs_needed: 8,
        can_cache_mem0,
        aborted: false,
    };

    let mut ops = OperatorsReader::new(body);
    while !ops.eof() {
        if ops.visit_operator(&mut scan).is_err() || scan.aborted {
            return (None, SmallVec::new(), SmallVec::new(), None);
        }
    }

    let PreScan {
        scores,
        get_counts,
        needs_zero,
        call_weight,
        mem0_weight,
        max_call_gprs_needed,
        ..
    } = scan;

    // Reserve enough allocatable GPRs (out of 12 on x86-64) for worst-case
    // call lowering:
    // - `lower_funcref` with >=4 GPR args (or 3 + multi-result) needs 9-10 -> max 2-3 pinned.
    // - `lower_import`, direct calls, and `lower_funcref` (<=2 GPR args) need <=8 -> max 4 pinned.
    let mut max_pinned_gpr = 12usize
        .saturating_sub(max_call_gprs_needed.max(8))
        .min(candidate_gprs.len());

    // Prefer caching mem0 base pointer whenever memory accesses outweigh
    // call-site reloads (imported memories save 2 dependent loads per access).
    let mem0_threshold = if mem0_imported {
        call_weight.saturating_add(1)
    } else {
        call_weight.saturating_mul(2).saturating_add(1)
    };
    let mut gpr_cursor = 0;
    let mem0_base_reg = if can_cache_mem0 && max_pinned_gpr > 0 && mem0_weight > mem0_threshold {
        let reg = candidate_gprs[gpr_cursor];
        gpr_cursor += 1;
        max_pinned_gpr -= 1;
        Some(reg)
    } else {
        None
    };

    let max_pinned_fpr = candidate_fprs.len();
    let min_score = call_weight.saturating_mul(2).saturating_add(1);
    let mut top_gpr: SmallVec<[(u32, u32, WasmValType); 4]> = SmallVec::new();
    let mut top_fpr: SmallVec<[(u32, u32, WasmValType); 4]> = SmallVec::new();

    for (idx, &score) in scores.iter().enumerate() {
        if score <= min_score {
            continue;
        }
        let ty = frame.get_wasm_local_prologue(idx as u32).ty;
        match ty {
            WasmValType::I32 | WasmValType::I64 if max_pinned_gpr > 0 => {
                if top_gpr.len() < max_pinned_gpr {
                    top_gpr.push((score, idx as u32, ty));
                } else if let Some((min_pos, &(min_s, _, _))) =
                    top_gpr.iter().enumerate().min_by_key(|(_, e)| e.0)
                {
                    if score > min_s {
                        top_gpr[min_pos] = (score, idx as u32, ty);
                    }
                }
            }
            WasmValType::F32 | WasmValType::F64 if max_pinned_fpr > 0 => {
                if top_fpr.len() < max_pinned_fpr {
                    top_fpr.push((score, idx as u32, ty));
                } else if let Some((min_pos, &(min_s, _, _))) =
                    top_fpr.iter().enumerate().min_by_key(|(_, e)| e.0)
                {
                    if score > min_s {
                        top_fpr[min_pos] = (score, idx as u32, ty);
                    }
                }
            }
            _ => {}
        }
    }
    top_gpr.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    top_fpr.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let mut result = SmallVec::new();
    for ((_, idx, ty), &reg) in top_gpr.into_iter().zip(candidate_gprs[gpr_cursor..].iter()) {
        result.push((idx, reg, ty));
    }
    for ((_, idx, ty), &reg) in top_fpr.into_iter().zip(candidate_fprs.iter()) {
        result.push((idx, reg, ty));
    }
    // Collect non-pinned defined locals that may be read before assignment.
    let mut zero_init = SmallVec::new();
    for idx in num_params..num_locals {
        if needs_zero[idx] && !result.iter().any(|&(p_idx, _, _)| p_idx == idx as u32) {
            zero_init.push(idx as u32);
        }
    }
    (mem0_base_reg, result, get_counts, Some(zero_init))
}
