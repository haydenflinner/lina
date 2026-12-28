//! Minimal standalone Lina runtime (`lina-rt`) for precompiled `LINABDL2` executables.
//!
//! Built with `default-features = false` on `lina-vm` and `lina-library`, and loads
//! precompiled `LINAPRG1` bytecode directly via `Vm::load_prebuilt_runtime` so fat-LTO
//! dead-code-eliminates `lina-parse`, `lina-solve`, `lina-compile` codegen, and all
//! stdlib source strings from the final binary.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

use shared::codec::hash_bytes_128;

const BUNDLE_V2_MAGIC: &[u8; 8] = b"LINABDL2";
const FOOTER_LEN: usize = 8 + 16 + 8;

fn load_self_program_bytes() -> Result<Vec<u8>, String> {
    let exe_path =
        std::env::current_exe().map_err(|e| format!("lina-rt: failed to locate current_exe: {e}"))?;
    let mut file =
        File::open(&exe_path).map_err(|e| format!("lina-rt: failed to open executable: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("lina-rt: failed to stat executable: {e}"))?
        .len();
    if file_len < FOOTER_LEN as u64 {
        return Err("lina-rt: no LINABDL2 bundle attached (run via `lina build --bin`)".into());
    }
    file.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
        .map_err(|e| format!("lina-rt: seek failed: {e}"))?;
    let mut footer = [0u8; FOOTER_LEN];
    file.read_exact(&mut footer)
        .map_err(|e| format!("lina-rt: footer read failed: {e}"))?;
    if &footer[24..32] != BUNDLE_V2_MAGIC {
        return Err("lina-rt: no LINABDL2 bundle attached (run via `lina build --bin`)".into());
    }
    let payload_len = u64::from_le_bytes(footer[0..8].try_into().expect("8 bytes"));
    let h0 = u64::from_le_bytes(footer[8..16].try_into().expect("8 bytes"));
    let h1 = u64::from_le_bytes(footer[16..24].try_into().expect("8 bytes"));
    let total_tail = payload_len
        .checked_add(FOOTER_LEN as u64)
        .ok_or_else(|| "lina-rt: bundle footer length overflow".to_string())?;
    if total_tail > file_len {
        return Err("lina-rt: corrupt bundle length".into());
    }
    file.seek(SeekFrom::Start(file_len - total_tail))
        .map_err(|e| format!("lina-rt: payload seek failed: {e}"))?;
    let mut payload = vec![0u8; payload_len as usize];
    file.read_exact(&mut payload)
        .map_err(|e| format!("lina-rt: payload read failed: {e}"))?;
    if hash_bytes_128(&payload) != [h0, h1] {
        return Err("lina-rt: bundle integrity hash mismatch".into());
    }
    Ok(payload)
}

fn main() {
    let payload = match load_self_program_bytes() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let program = match compile::Program::decode_runtime(&payload) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to decode bundled program: {e}");
            std::process::exit(1);
        }
    };
    let mut vm = vm::Vm::new();
    vm.load_prebuilt_runtime(program, library::std_runtime);
    let args: Vec<String> = std::env::args().collect();
    vm.fixture::<library::ScriptArgs>().set(args);
    if let Err(e) = vm.run() {
        eprintln!("runtime error: {e:?}");
        std::process::exit(1);
    }
}
