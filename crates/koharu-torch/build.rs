use std::{env, fs, path::PathBuf};

use quote::{format_ident, quote, ToTokens};
use syn::{parse::Parser, FnArg, Ident, Pat, ReturnType, Signature, Token, Type};

fn main() {
    // The C header fixes the ABI, but cannot express tensor ownership, optional
    // arguments, or how many outputs a function writes through a tensor pointer.
    const OPS: &str = "src/wrappers/tensor_ops.def";
    println!("cargo:rerun-if-changed={OPS}");
    // Method arity and tuple shapes come from LibTorch.
    let mut generated = String::from(
        "#[allow(clippy::too_many_arguments, clippy::type_complexity)]\nimpl Tensor {\n",
    );
    let parse = |input: syn::parse::ParseStream<'_>| {
        while !input.is_empty() {
            let symbol: Ident = input.parse()?;
            input.parse::<Token![=>]>()?;
            let mut sig: Signature = input.parse()?;
            input.parse::<Token![;]>()?;
            let mut args = Vec::new();
            let mut native = Vec::new();
            let mut setup = Vec::new();
            for input in std::mem::take(&mut sig.inputs) {
                let FnArg::Typed(arg) = &input else {
                    panic!("use a named this parameter for the receiver of {symbol}");
                };
                let Pat::Ident(binding) = arg.pat.as_ref() else {
                    panic!("expected a named argument in {symbol}")
                };
                let name = &binding.ident;
                let ty = arg.ty.to_token_stream().to_string().replace(' ', "");
                // Out parameters and some gradients precede the receiver in C.
                if name == "this" {
                    let receiver = match ty.as_str() {
                        "&Tensor" => syn::parse_quote!(&self),
                        "&mutTensor" => syn::parse_quote!(&mut self),
                        _ => panic!("invalid receiver type for {symbol}"),
                    };
                    sig.inputs.insert(0, receiver);
                    native.push(quote!(self.c_tensor));
                    continue;
                }
                args.push(name.clone());
                native.push(match ty.as_str() {
                    "i64" | "f64" => quote!(#name),
                    "bool" => quote!(if #name { 1 } else { 0 }),
                    "&Tensor" => quote!(#name.c_tensor),
                    "S" => quote!(#name.into().c_scalar),
                    "Option<T>" => {
                        quote!(#name.as_ref().map_or(std::ptr::null_mut(), |t| t.borrow().c_tensor))
                    }
                    "&[T]" => quote!(ptr_list(#name).as_ptr(), #name.len() as i32),
                    "&[Option<T>]" => quote!(ptr_list_opt(#name).as_ptr(), #name.len() as i32),
                    "&str" => quote!(#name.as_ptr(), #name.len() as i32),
                    "implIntList" | "implIntListOption" | "implDoubleList" => {
                        quote!(#name.as_ptr(), #name.len_i32())
                    }
                    "Kind" | "Device" => quote!(#name.c_int()),
                    "(Kind,Device)" => quote!(#name.0.c_int(), #name.1.c_int()),
                    "Layout" => quote!(#name.to_i8()),
                    "Option<Layout>" => quote!(#name.map_or(-1, |s| s.to_i8())),
                    "crate::Reduction" => quote!(#name.to_int()),
                    "implInto<Option<Kind>>" => quote!(#name.into().map_or(-1, |s| s.c_int())),
                    "implInto<Option<f64>>" | "implInto<Option<i64>>" => {
                        setup.push(quote!(let #name = #name.into();));
                        let default = if ty == "implInto<Option<f64>>" {
                            quote!(f64::NAN)
                        } else {
                            quote!(0i64)
                        };
                        quote!(#name.unwrap_or(#default), #name.is_none() as i8)
                    }
                    _ => panic!("unknown parameter {ty} for {symbol}"),
                });
                sig.inputs.push(input);
            }

            let output: Type = match &sig.output {
                ReturnType::Default => syn::parse_quote!(()),
                ReturnType::Type(_, ty) => *ty.clone(),
            };
            let result_type = output.to_token_stream().to_string().replace(' ', "");
            let body = match result_type.as_str() {
                "()" => quote! {
                    unsafe_torch_err!(#symbol(#(#native),*));
                    Ok(())
                },
                "i64" | "f64" | "bool" => {
                    let result = if result_type == "bool" {
                        quote!(return_ != 0)
                    } else {
                        quote!(return_)
                    };
                    quote! {
                        let return_;
                        unsafe_torch_err!(return_ = #symbol(#(#native),*));
                        Ok(#result)
                    }
                }
                "Vec<Tensor>" => quote! {
                    let c_tensors = unsafe_torch_err!(#symbol(#(#native),*));
                    let mut r__ = vec![];
                    let mut i = 0;
                    loop {
                        let c__ = unsafe { *c_tensors.add(i) };
                        if c__.is_null() { break; }
                        r__.push(Tensor { c_tensor: c__ });
                        i += 1;
                    }
                    unsafe { libc::free(c_tensors as *mut libc::c_void) }
                    Ok(r__)
                },
                _ => {
                    let count = match &output {
                        Type::Path(path) if path.path.is_ident("Tensor") => 1,
                        Type::Tuple(tuple) => {
                            for element in &tuple.elems {
                                assert!(
                                    matches!(element, Type::Path(path) if path.path.is_ident("Tensor")),
                                    "non-tensor output for {symbol}"
                                );
                            }
                            tuple.elems.len()
                        }
                        _ => panic!("unknown output {result_type} for {symbol}"),
                    };
                    let indices = (0..count).map(syn::Index::from);
                    let tensors = quote!(#(Tensor { c_tensor: c_tensors[#indices] }),*);
                    let result = if count == 1 {
                        tensors
                    } else {
                        quote!((#tensors))
                    };
                    let count = syn::Index::from(count);
                    quote! {
                        let mut c_tensors = [std::ptr::null_mut(); #count];
                        unsafe_torch_err!(#symbol(c_tensors.as_mut_ptr() #(, #native)*));
                        Ok(#result)
                    }
                }
            };
            // Some infallible names use g_ to avoid collisions with existing methods.
            let name = sig.ident.to_string();
            let fallible = format_ident!("f_{}", name.strip_prefix("g_").unwrap_or(&name));
            let prefix = if sig.receiver().is_some() {
                quote!(self.)
            } else {
                quote!(Tensor::)
            };
            let generics = &sig.generics;
            let inputs = &sig.inputs;
            generated.push_str(
                &quote! {
                    pub fn #fallible #generics (#inputs) -> Result<#output, TchError> { #(#setup)* #body }
                    pub #sig { #prefix #fallible(#(#args),*).unwrap() }
                }
                .to_string(),
            );
            generated.push('\n');
        }
        Ok(())
    };
    parse.parse_str(&fs::read_to_string(OPS).unwrap()).unwrap();
    generated.push('}');
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("tensor_ops.rs"),
        generated,
    )
    .unwrap();
}
