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
    ModuleTranslation, ModuleTypesBuilder, Tunables, VMOffsets, WasmFuncType, WasmValType,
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

        let env = FuncEnv::new(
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
        let pinned = select_pinned_locals(
            &frame,
            body.clone(),
            &[regs::rbx(), regs::r12(), regs::r13(), regs::r15()],
        );
        for &(_, reg, _) in &pinned {
            gpr.reserve(reg);
        }
        frame.set_pinned_locals(pinned);
        let regalloc = RegAlloc::from(gpr, fpr_bit_set());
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

/// Fast single-pass frequency scan selecting up to `candidate_regs.len()` hot
/// `i32`/`i64` Wasm locals to pin in dedicated GPRs for this function.
fn select_pinned_locals(
    frame: &Frame<crate::codegen::Prologue>,
    body: BinaryReader<'_>,
    candidate_regs: &[Reg],
) -> SmallVec<[(u32, Reg, WasmValType); 4]> {
    let num_locals = frame.wasm_locals_len();
    if num_locals == 0 || candidate_regs.is_empty() {
        return SmallVec::new();
    }

    let mut scores: SmallVec<[u32; 32]> = smallvec![0u32; num_locals];
    let mut loop_stack: SmallVec<[bool; 32]> = SmallVec::new();
    let mut loop_depth: u32 = 0;
    let mut call_weight: u32 = 0;
    let mut has_call = false;
    let mut has_call_indirect = false;

    let mut ops = OperatorsReader::new(body);
    while !ops.eof() {
        let Ok(op) = ops.read() else {
            return SmallVec::new();
        };
        match op {
            Operator::TryTable { .. } => return SmallVec::new(),
            Operator::Loop { .. } => {
                loop_stack.push(true);
                loop_depth += 1;
            }
            Operator::Block { .. } | Operator::If { .. } => {
                loop_stack.push(false);
            }
            Operator::End => {
                if loop_stack.pop() == Some(true) {
                    loop_depth = loop_depth.saturating_sub(1);
                }
            }
            Operator::LocalGet { local_index }
            | Operator::LocalSet { local_index }
            | Operator::LocalTee { local_index } => {
                if let Some(s) = scores.get_mut(local_index as usize) {
                    *s = s.saturating_add(1u32 << loop_depth.min(4));
                }
            }
            Operator::CallIndirect { .. } | Operator::ReturnCallIndirect { .. } => {
                has_call_indirect = true;
                call_weight = call_weight.saturating_add(1u32 << loop_depth.min(4));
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
                call_weight = call_weight.saturating_add(1u32 << loop_depth.min(4));
            }
            _ => {}
        }
    }

    // Reserve enough allocatable GPRs for worst-case call lowering:
    // - `lower_funcref` needs up to 10 GPRs (6 arg regs + rax + 3 temps) -> max 2 pinned.
    // - `lower_import` needs up to 9 GPRs (6 arg regs + rax + 2 temps) -> max 3 pinned.
    // - Leaf functions need at most 8 GPRs -> max 4 pinned.
    let max_pinned = if has_call_indirect {
        2
    } else if has_call {
        3
    } else {
        4
    }
    .min(candidate_regs.len());

    let min_score = call_weight.saturating_mul(2).saturating_add(1);
    let mut top: SmallVec<[(u32, u32, WasmValType); 4]> = SmallVec::new();
    for (idx, &score) in scores.iter().enumerate() {
        if score <= min_score {
            continue;
        }
        let ty = frame.get_wasm_local_prologue(idx as u32).ty;
        if !matches!(ty, WasmValType::I32 | WasmValType::I64) {
            continue;
        }
        if top.len() < max_pinned {
            top.push((score, idx as u32, ty));
        } else if let Some((min_pos, &(min_s, _, _))) =
            top.iter().enumerate().min_by_key(|(_, e)| e.0)
        {
            if score > min_s {
                top[min_pos] = (score, idx as u32, ty);
            }
        }
    }
    top.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let mut result = SmallVec::new();
    for ((_, idx, ty), &reg) in top.into_iter().zip(candidate_regs.iter()) {
        result.push((idx, reg, ty));
    }
    result
}
