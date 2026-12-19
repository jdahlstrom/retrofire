#![no_std]
#![cfg_attr(feature = "core_io", feature(alloc_io))]

extern crate alloc;
extern crate core;
#[cfg(feature = "std")]
extern crate std;

pub mod io;
pub mod isect;
pub mod solids;

pub use isect::Intersect;
