//! Packed snapshots for browser kernels. Keep the VM private so every
//! execution boundary, including a fault after a partial write, invalidates
//! cached reads. Copies of VM handles cost nothing.
use crate::{Val, Vm};
use std::collections::HashMap;

struct Snapshot {
    generation: u64,
    length: usize,
    bytes: Vec<u8>,
    current: bool,
}

// r[impl lina.array.resident]
pub struct ColumnVm {
    vm: Vm,
    last: u64,
    columns: HashMap<(String, String), Snapshot>,
}

impl ColumnVm {
    pub fn new(vm: Vm) -> Self {
        Self {
            vm,
            last: 0,
            columns: HashMap::new(),
        }
    }

    pub fn invoke(&mut self, name: &str) -> Result<(), String> {
        for snap in self.columns.values_mut() {
            snap.current = false;
        }
        self.vm
            .call_fn_inspect(name)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    pub fn snapshot(&mut self, name: &str, format: &str) -> Result<(u64, usize), String> {
        let key = (name.to_owned(), format.to_owned());
        if let Some(s) = self.columns.get(&key)
            && s.current
        {
            return Ok((s.generation, s.length));
        }
        let (length, bytes) = self
            .vm
            .read_column(name, |v| pack(v, format))
            .ok_or_else(|| format!("no live column {name}"))?
            .ok_or_else(|| format!("column {name} cannot use {format}"))?;
        // Check exact bytes after a potential write. Native code and
        // the JIT can both update the same buffer through another name.
        if let Some(s) = self.columns.get_mut(&key)
            && s.length == length
            && s.bytes == bytes
        {
            s.current = true;
            return Ok((s.generation, length));
        }
        self.last = self
            .last
            .checked_add(1)
            .ok_or("column generation exhausted")?;
        self.columns.insert(
            key,
            Snapshot {
                generation: self.last,
                length,
                bytes,
                current: true,
            },
        );
        Ok((self.last, length))
    }

    pub fn bytes(&self, generation: u64) -> Option<&[u8]> {
        self.columns
            .values()
            .find(|s| s.generation == generation)
            .map(|s| s.bytes.as_slice())
    }
}

fn pack(v: Val<'_>, format: &str) -> Option<(usize, Vec<u8>)> {
    let n = v.seq_len()?;
    let width = match format {
        "u1" => 0,
        "u8" => 1,
        "u16" => 2,
        "u32" | "i32" | "f32" => 4,
        _ => return None,
    };
    let mut bytes = Vec::with_capacity(n.checked_mul(width)?);
    if width == 0 {
        bytes.resize(n.div_ceil(32) * 4, 0);
    }
    for i in 0..n {
        let x = v.seq_get(i)?;
        match format {
            "u1" => {
                if x.as_bool()? {
                    bytes[i / 8] |= 1 << (i % 8)
                }
            }
            "u8" => bytes.push(u8::try_from(x.as_int()?).ok()?),
            "u16" => bytes.extend(u16::try_from(x.as_int()?).ok()?.to_le_bytes()),
            "u32" => bytes.extend(u32::try_from(x.as_int()?).ok()?.to_le_bytes()),
            "i32" => bytes.extend(i32::try_from(x.as_int()?).ok()?.to_le_bytes()),
            "f32" => bytes.extend((x.as_float()? as f32).to_le_bytes()),
            _ => return None,
        }
    }
    Some((n, bytes))
}
