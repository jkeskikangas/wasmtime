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
use wasmparser::{
    BinaryReader, FuncValidator, FunctionBody, Operator, OperatorsReader, ValidatorResources,
};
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
    let mut scores: SmallVec<[u32; 32]> = smallvec![0u32; num_locals];
    let mut get_counts: SmallVec<[u8; 64]> = smallvec![0u8; num_locals];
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
    let mut assigned_undo: SmallVec<[u32; 64]> = SmallVec::new();
    let mut undo_marks: SmallVec<[usize; 32]> = SmallVec::new();
    let mut ctrl_depth: u16 = 0;

    let mut loop_stack: SmallVec<[bool; 32]> = SmallVec::new();
    let mut loop_depth: u32 = 0;
    let mut call_weight: u32 = 0;
    let mut mem0_weight: u32 = 0;
    let mut has_call = false;
    let mut has_call_indirect = false;

    let mut ops = OperatorsReader::new(body);
    while !ops.eof() {
        let Ok(op) = ops.read() else {
            return (None, SmallVec::new(), SmallVec::new(), None);
        };
        let w = 1u32 << loop_depth.min(4);
        match op {
            Operator::TryTable { .. } => return (None, SmallVec::new(), SmallVec::new(), None),
            Operator::Loop { .. } => {
                loop_stack.push(true);
                loop_depth += 1;
                undo_marks.push(assigned_undo.len());
                ctrl_depth = ctrl_depth.saturating_add(1);
            }
            Operator::Block { .. } | Operator::If { .. } => {
                loop_stack.push(false);
                undo_marks.push(assigned_undo.len());
                ctrl_depth = ctrl_depth.saturating_add(1);
            }
            Operator::Else => {
                let mark = undo_marks.last().copied().unwrap_or(0);
                while assigned_undo.len() > mark {
                    let idx = assigned_undo.pop().unwrap() as usize;
                    assigned_depth[idx] = u16::MAX;
                }
            }
            Operator::End => {
                if loop_stack.pop() == Some(true) {
                    loop_depth = loop_depth.saturating_sub(1);
                }
                if let Some(mark) = undo_marks.pop() {
                    while assigned_undo.len() > mark {
                        let idx = assigned_undo.pop().unwrap() as usize;
                        assigned_depth[idx] = u16::MAX;
                    }
                }
                ctrl_depth = ctrl_depth.saturating_sub(1);
            }
            Operator::LocalGet { local_index } => {
                let idx = local_index as usize;
                if let Some(&d) = assigned_depth.get(idx) {
                    if d > ctrl_depth {
                        needs_zero[idx] = true;
                    }
                }
                if let Some(c) = get_counts.get_mut(idx) {
                    *c = c.saturating_add(1).min(2);
                }
                if let Some(s) = scores.get_mut(idx) {
                    *s = s.saturating_add(w);
                }
            }
            Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => {
                let idx = local_index as usize;
                if let Some(d) = assigned_depth.get_mut(idx) {
                    if *d == u16::MAX && ctrl_depth < u16::MAX {
                        *d = ctrl_depth;
                        assigned_undo.push(local_index);
                    }
                }
                if let Some(s) = scores.get_mut(idx) {
                    *s = s.saturating_add(w);
                }
            }
            Operator::I32Load { memarg }
            | Operator::I64Load { memarg }
            | Operator::F32Load { memarg }
            | Operator::F64Load { memarg }
            | Operator::I32Load8S { memarg }
            | Operator::I32Load8U { memarg }
            | Operator::I32Load16S { memarg }
            | Operator::I32Load16U { memarg }
            | Operator::I64Load8S { memarg }
            | Operator::I64Load8U { memarg }
            | Operator::I64Load16S { memarg }
            | Operator::I64Load16U { memarg }
            | Operator::I64Load32S { memarg }
            | Operator::I64Load32U { memarg }
            | Operator::I32Store { memarg }
            | Operator::I64Store { memarg }
            | Operator::F32Store { memarg }
            | Operator::F64Store { memarg }
            | Operator::I32Store8 { memarg }
            | Operator::I32Store16 { memarg }
            | Operator::I64Store8 { memarg }
            | Operator::I64Store16 { memarg }
            | Operator::I64Store32 { memarg } => {
                if can_cache_mem0 && matches!(memarg.target, wasmparser::MemArgTarget::Memory(0)) {
                    mem0_weight = mem0_weight.saturating_add(w);
                }
            }
            Operator::CallIndirect { .. } | Operator::ReturnCallIndirect { .. } => {
                has_call_indirect = true;
                call_weight = call_weight.saturating_add(w);
            }
            Operator::Call { .. }
            | Operator::ReturnCall { .. }
            | Operator::MemoryGrow { .. }
            | Operator::TableGrow { .. }
            | Operator::TableGet { .. }
            | Operator::MemoryCopy { .. }
            | Operator::MemoryFill { .. }
            | Operator::MemoryInit { .. }
            | Operator::TableCopy { .. }
            | Operator::TableFill { .. }
            | Operator::TableInit { .. } => {
                has_call = true;
                call_weight = call_weight.saturating_add(w);
            }
            _ => {}
        }
    }

    // Reserve enough allocatable GPRs for worst-case call lowering:
    // - `lower_funcref` needs up to 10 GPRs (6 arg regs + rax + 3 temps) -> max 2 pinned.
    // - `lower_import` needs up to 9 GPRs (6 arg regs + rax + 2 temps) -> max 3 pinned.
    // - Leaf functions need at most 8 GPRs -> max 4 pinned.
    let mut max_pinned_gpr = if has_call_indirect {
        2
    } else if has_call {
        3
    } else {
        4
    }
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
