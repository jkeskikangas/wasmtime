use cranelift_codegen::isa::unwind::UnwindInfoKind;
use object::write::{Object, SymbolId};
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::mem;
use std::sync::{Arc, RwLock};
use wasmparser::FuncValidatorAllocations;
use wasmtime_cranelift::CompiledFunction;
use wasmtime_environ::component::ComponentTranslation;
use wasmtime_environ::error::Result;
use wasmtime_environ::{
    CompileError, CompiledFunctionBody, DefinedFuncIndex, FuncKey, FunctionBodyData, FunctionLoc,
    ModuleTranslation, ModuleTypesBuilder, PrimaryMap, StaticModuleIndex, Tunables, VMOffsets,
};
use winch_codegen::{BuiltinFunctions, CallingConvention, TargetIsa};

thread_local! {
    static THREAD_VALIDATOR_ALLOCS: RefCell<FuncValidatorAllocations> =
        RefCell::new(FuncValidatorAllocations::default());
}

pub(crate) struct Compiler {
    isa: Box<dyn TargetIsa>,
    trampolines: NoInlineCompiler,
    tunables: Tunables,
}

impl Compiler {
    pub fn new(
        isa: Box<dyn TargetIsa>,
        trampolines: Box<dyn wasmtime_environ::Compiler>,
        tunables: Tunables,
    ) -> Self {
        Self {
            isa,
            trampolines: NoInlineCompiler::new(trampolines, tunables.clone()),
            tunables,
        }
    }

    fn take_validator_allocs() -> FuncValidatorAllocations {
        THREAD_VALIDATOR_ALLOCS.with(|cell| mem::take(&mut *cell.borrow_mut()))
    }

    fn return_validator_allocs(allocs: FuncValidatorAllocations) {
        THREAD_VALIDATOR_ALLOCS.with(|cell| {
            *cell.borrow_mut() = allocs;
        });
    }

    /// Emit unwind info into the [`CompiledFunction`].
    fn emit_unwind_info(
        &self,
        compiled_function: &mut CompiledFunction,
    ) -> Result<(), CompileError> {
        let kind = match self.isa.triple().operating_system {
            target_lexicon::OperatingSystem::Windows => UnwindInfoKind::Windows,
            _ => UnwindInfoKind::SystemV,
        };

        if let Some(info) = self
            .isa
            .emit_unwind_info(&compiled_function.buffer, kind)
            .map_err(|e| CompileError::Codegen(format!("{e:?}")))?
        {
            compiled_function.set_unwind_info(info);
        }

        Ok(())
    }
}

fn box_dyn_any_compiled_function(f: CompiledFunction) -> Box<dyn Any + Send + Sync> {
    let b = box_dyn_any(f);
    debug_assert!(b.is::<CompiledFunction>());
    b
}

fn box_dyn_any(x: impl Any + Send + Sync) -> Box<dyn Any + Send + Sync> {
    log::trace!(
        "making Box<dyn Any + Send + Sync> of {}",
        std::any::type_name_of_val(&x)
    );
    let b = Box::new(x);
    let r: &(dyn Any + Sync + Send) = &*b;
    log::trace!("  --> {r:#p}");
    b
}

impl wasmtime_environ::Compiler for Compiler {
    fn inlining_compiler(&self) -> Option<&dyn wasmtime_environ::InliningCompiler> {
        None
    }

    fn compile_function(
        &self,
        translation: &ModuleTranslation<'_>,
        key: FuncKey,
        data: FunctionBodyData<'_>,
        types: &ModuleTypesBuilder,
        _component: Option<wasmtime_environ::EnclosingComponent<'_>>,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        log::trace!("compiling function: {key:?} = {symbol:?}");

        let (module_index, def_func_index) = key.unwrap_defined_wasm_function();
        debug_assert_eq!(module_index, translation.module_index());

        let index = translation.module.func_index(def_func_index);
        let sig = translation.module.functions[index]
            .signature
            .unwrap_module_type_index();
        let ty = types[sig].unwrap_func();
        let FunctionBodyData {
            body, validator, ..
        } = data;
        let pointer_size = self.isa.pointer_bytes();
        let vmoffsets = VMOffsets::new(pointer_size, &translation.module);
        let mut builtins = BuiltinFunctions::new(
            &vmoffsets,
            self.isa.wasmtime_call_conv(),
            CallingConvention::Default,
        );
        let mut validator = validator.into_validator(Self::take_validator_allocs());
        let func = self
            .isa
            .compile_function(
                ty,
                &body,
                translation,
                types,
                &mut builtins,
                &mut validator,
                &self.tunables,
            )
            .map_err(|e| CompileError::Codegen(format!("{e:?}")));
        Self::return_validator_allocs(validator.into_allocations());
        let (mut func, needs_gc_heap) = func?;

        let reader = body.get_binary_reader();
        func.set_address_map(
            reader.original_position() as u32,
            reader.bytes_remaining() as u32,
            self.tunables.generate_address_map,
        );

        if self.isa.flags().unwind_info() {
            self.emit_unwind_info(&mut func)?;
        }

        Ok(CompiledFunctionBody {
            code: box_dyn_any_compiled_function(func),
            needs_gc_heap,
        })
    }

    fn compile_trampoline(
        &self,
        translation: Option<&ModuleTranslation<'_>>,
        key: FuncKey,
        types: &ModuleTypesBuilder,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        self.trampolines
            .compile_trampoline(translation, key, types, symbol)
    }

    fn append_code(
        &self,
        obj: &mut Object<'static>,
        funcs: &[(String, FuncKey, Box<dyn Any + Send + Sync>)],
        resolve_reloc: &(dyn Fn(usize, wasmtime_environ::FuncKey) -> usize + Sync),
    ) -> Result<Vec<(Option<SymbolId>, FunctionLoc)>> {
        self.trampolines.append_code(obj, funcs, resolve_reloc)
    }

    fn triple(&self) -> &target_lexicon::Triple {
        self.isa.triple()
    }

    fn flags(&self) -> Vec<(&'static str, wasmtime_environ::FlagValue<'static>)> {
        wasmtime_cranelift::clif_flags_to_wasmtime(self.isa.flags().iter())
    }

    fn isa_flags(&self) -> Vec<(&'static str, wasmtime_environ::FlagValue<'static>)> {
        wasmtime_cranelift::clif_flags_to_wasmtime(self.isa.isa_flags())
    }

    fn is_branch_protection_enabled(&self) -> bool {
        self.isa.is_branch_protection_enabled()
    }

    fn component_compiler(&self) -> &dyn wasmtime_environ::component::ComponentCompiler {
        self.trampolines.component_compiler()
    }

    fn append_dwarf<'a>(
        &self,
        _obj: &mut Object<'_>,
        _translations: &'a PrimaryMap<StaticModuleIndex, ModuleTranslation<'a>>,
        _get_func: &'a dyn Fn(
            StaticModuleIndex,
            DefinedFuncIndex,
        ) -> (Option<SymbolId>, &'a (dyn Any + Send + Sync)),
        _dwarf_package_bytes: Option<&'a [u8]>,
        _tunables: &'a Tunables,
    ) -> Result<()> {
        todo!()
    }

    fn create_systemv_cie(&self) -> Option<gimli::write::CommonInformationEntry> {
        self.isa.create_systemv_cie()
    }

    fn compiled_function_relocation_targets<'a>(
        &'a self,
        func: &'a dyn Any,
    ) -> Box<dyn Iterator<Item = FuncKey> + 'a> {
        self.trampolines.compiled_function_relocation_targets(func)
    }

    fn release_caches(&self) {
        self.trampolines.release_caches();
    }
}

type TrampolineSigKey = (
    Vec<wasmtime_environ::WasmValType>,
    Vec<wasmtime_environ::WasmValType>,
);

/// A wrapper around another `Compiler` implementation that may or may not be an
/// inlining compiler and turns it into a non-inlining compiler.
struct NoInlineCompiler {
    inner: Box<dyn wasmtime_environ::Compiler>,
    tunables: Tunables,
    array_to_wasm_cache: RwLock<HashMap<TrampolineSigKey, Arc<CompiledFunction>>>,
}

impl NoInlineCompiler {
    fn new(inner: Box<dyn wasmtime_environ::Compiler>, tunables: Tunables) -> Self {
        Self {
            inner,
            tunables,
            array_to_wasm_cache: RwLock::new(HashMap::new()),
        }
    }
}

impl wasmtime_environ::Compiler for NoInlineCompiler {
    fn inlining_compiler(&self) -> Option<&dyn wasmtime_environ::InliningCompiler> {
        None
    }

    fn compile_function(
        &self,
        translation: &ModuleTranslation<'_>,
        key: FuncKey,
        data: FunctionBodyData<'_>,
        types: &ModuleTypesBuilder,
        component: Option<wasmtime_environ::EnclosingComponent<'_>>,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        let input = data.body.clone();
        let mut body =
            self.inner
                .compile_function(translation, key, data, types, component, symbol)?;
        if let Some(c) = self.inner.inlining_compiler() {
            c.finish_compiling(&mut body, Some(input), symbol)
                .map_err(|e| CompileError::Codegen(e.to_string()))?;
        }
        Ok(body)
    }

    fn compile_trampoline(
        &self,
        translation: Option<&ModuleTranslation<'_>>,
        key: FuncKey,
        types: &ModuleTypesBuilder,
        symbol: &str,
    ) -> Result<CompiledFunctionBody, CompileError> {
        let cache_info = match key {
            FuncKey::ArrayToWasmTrampoline(module_index, def_func_index)
                if !self.tunables.debug_guest
                    && !self.tunables.debug_native
                    && self.tunables.rr.is_none() =>
            {
                let tr = translation.unwrap();
                let func_index = tr.module.func_index(def_func_index);
                let sig = tr.module.functions[func_index]
                    .signature
                    .unwrap_module_type_index();
                let func_ty = types[sig].unwrap_func();
                let sig_key = (func_ty.params().to_vec(), func_ty.results().to_vec());
                let callee_key = FuncKey::DefinedWasmFunction(module_index, def_func_index);
                Some((sig_key, callee_key))
            }
            _ => None,
        };
        if let Some((ref sig_key, callee_key)) = cache_info {
            if let Some(template) = self
                .array_to_wasm_cache
                .read()
                .unwrap()
                .get(sig_key)
                .cloned()
            {
                return Ok(CompiledFunctionBody {
                    code: box_dyn_any_compiled_function(template.clone_retargeted(callee_key)),
                    needs_gc_heap: false,
                });
            }
        }
        let mut body = self
            .inner
            .compile_trampoline(translation, key, types, symbol)?;
        if let Some(c) = self.inner.inlining_compiler() {
            c.finish_compiling(&mut body, None, symbol)
                .map_err(|e| CompileError::Codegen(e.to_string()))?;
        }
        if let Some((sig_key, callee_key)) = cache_info {
            if let Some(compiled) = body.code.downcast_ref::<CompiledFunction>() {
                let mut cache = self.array_to_wasm_cache.write().unwrap();
                cache
                    .entry(sig_key)
                    .or_insert_with(|| Arc::new(compiled.clone_retargeted(callee_key)));
            }
        }
        Ok(body)
    }

    fn compiled_function_relocation_targets<'a>(
        &'a self,
        func: &'a dyn Any,
    ) -> Box<dyn Iterator<Item = FuncKey> + 'a> {
        self.inner.compiled_function_relocation_targets(func)
    }

    fn append_code(
        &self,
        obj: &mut Object<'static>,
        funcs: &[(String, FuncKey, Box<dyn Any + Send + Sync>)],
        resolve_reloc: &(dyn Fn(usize, FuncKey) -> usize + Sync),
    ) -> Result<Vec<(Option<SymbolId>, FunctionLoc)>> {
        self.inner.append_code(obj, funcs, resolve_reloc)
    }

    fn triple(&self) -> &target_lexicon::Triple {
        self.inner.triple()
    }

    fn flags(&self) -> Vec<(&'static str, wasmtime_environ::FlagValue<'static>)> {
        self.inner.flags()
    }

    fn isa_flags(&self) -> Vec<(&'static str, wasmtime_environ::FlagValue<'static>)> {
        self.inner.isa_flags()
    }

    fn is_branch_protection_enabled(&self) -> bool {
        self.inner.is_branch_protection_enabled()
    }

    fn component_compiler(&self) -> &dyn wasmtime_environ::component::ComponentCompiler {
        self
    }

    fn append_dwarf<'a>(
        &self,
        obj: &mut Object<'_>,
        translations: &'a PrimaryMap<StaticModuleIndex, ModuleTranslation<'a>>,
        get_func: &'a dyn Fn(
            StaticModuleIndex,
            DefinedFuncIndex,
        ) -> (Option<SymbolId>, &'a (dyn Any + Send + Sync)),
        dwarf_package_bytes: Option<&'a [u8]>,
        tunables: &'a Tunables,
    ) -> Result<()> {
        self.inner
            .append_dwarf(obj, translations, get_func, dwarf_package_bytes, tunables)
    }

    fn release_caches(&self) {
        self.array_to_wasm_cache.write().unwrap().clear();
        self.inner.release_caches();
    }
}

impl wasmtime_environ::component::ComponentCompiler for NoInlineCompiler {
    fn compile_component_trampoline(
        &self,
        component: &wasmtime_environ::component::ComponentTranslation,
        types: &wasmtime_environ::component::ComponentTypesBuilder,
        key: FuncKey,
        abi: wasmtime_environ::Abi,
        tunables: &Tunables,
        symbol: &str,
    ) -> Result<CompiledFunctionBody> {
        let mut body = self
            .inner
            .component_compiler()
            .compile_component_trampoline(component, types, key, abi, tunables, symbol)?;
        if let Some(c) = self.inner.inlining_compiler() {
            c.finish_compiling(&mut body, None, symbol)
                .map_err(|e| CompileError::Codegen(e.to_string()))?;
        }
        Ok(body)
    }

    fn compile_intrinsic(
        &self,
        tunables: &Tunables,
        component: &ComponentTranslation,
        types: &wasmtime_environ::component::ComponentTypesBuilder,
        intrinsic: wasmtime_environ::component::UnsafeIntrinsic,
        abi: wasmtime_environ::Abi,
        symbol: &str,
    ) -> Result<CompiledFunctionBody> {
        let mut body = self
            .inner
            .component_compiler()
            .compile_intrinsic(tunables, component, types, intrinsic, abi, symbol)?;
        if let Some(c) = self.inner.inlining_compiler() {
            c.finish_compiling(&mut body, None, symbol)
                .map_err(|e| CompileError::Codegen(e.to_string()))?;
        }
        Ok(body)
    }
}
