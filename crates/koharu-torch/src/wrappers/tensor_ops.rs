use crate::{Device, Kind, Layout, Scalar, TchError, Tensor};
use koharu_torch_sys::c_generated::*;
use koharu_torch_sys::*;
use std::borrow::Borrow;
use std::convert::Into;

fn ptr_list_opt<T: Borrow<Tensor>>(l: &[Option<T>]) -> Vec<*mut C_tensor> {
    l.iter()
        .map(|x| {
            x.as_ref()
                .map_or(std::ptr::null_mut(), |x| x.borrow().c_tensor)
        })
        .collect()
}

fn ptr_list<T: Borrow<Tensor>>(l: &[T]) -> Vec<*mut C_tensor> {
    l.iter().map(|x| x.borrow().c_tensor).collect()
}

include!(concat!(env!("OUT_DIR"), "/tensor_ops.rs"));
